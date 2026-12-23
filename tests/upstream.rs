use provider_soup::config::{ProviderConfig, RequestRules};
use provider_soup::credentials::Credentials;
use provider_soup::format::Sse;
use provider_soup::registry::Registry;
use provider_soup::upstream::{
    RawObject, SseDecoder, base_url, encode_sse, headers, redact, retry_after, secrets,
};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> (Self, Credentials) {
        let id = std::process::id();
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("upstream-{name}-{id}"));
        let _ = fs::remove_dir_all(&path);
        let credentials = Credentials::open(path.join("credentials.toml")).unwrap();
        (Self(path), credentials)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn provider(kind: &str, base_url: &str, header: &str) -> ProviderConfig {
    let text = format!(
        r#"
name = "Test"
kind = "{kind}"
website = "https://example.com"
docs = "https://example.com"
format = "openai_chat"
base_url = "{base_url}"
[auth]
type = "api_key"
[headers]
x-value = "{header}"
[variables.v]
prompt = "Value"
[models]
list_path = "/models"
"#
    );
    ProviderConfig::parse("test", &text).unwrap()
}

fn event(name: Option<&str>, data: &str) -> Sse {
    Sse {
        event: name.map(Into::into),
        data: data.into(),
    }
}

const STREAM: &str = "\u{feff}: hello\r\nevent: one\r\ndata: {\"a\":\"\u{e9}\u{1f600}\"}\r\n\r\ndata:x\ndata: y\nid: 4\nretry: 10\n\n: ping\n\nevent: none\n\ndata\n\rdata: last";

fn expected() -> Vec<Sse> {
    vec![
        event(Some("one"), "{\"a\":\"\u{e9}\u{1f600}\"}"),
        event(None, "x\ny"),
        event(None, ""),
        event(None, "last"),
    ]
}

#[test]
fn events_are_the_same_wherever_the_bytes_are_cut() {
    let bytes = STREAM.as_bytes();
    for first in 0..bytes.len() {
        for second in [first, first + 1, (first + 7).min(bytes.len())] {
            let mut decoder = SseDecoder::new(1000);
            let mut events = Vec::new();
            for part in [&bytes[..first], &bytes[first..second], &bytes[second..]] {
                events.extend(decoder.push(part).unwrap());
            }
            events.extend(decoder.finish());
            assert_eq!(events, expected(), "cut at {first} and {second}");
        }
    }
    let mut decoder = SseDecoder::new(1000);
    let mut events: Vec<_> = bytes
        .iter()
        .flat_map(|byte| decoder.push(&[*byte]).unwrap())
        .collect();
    events.extend(decoder.finish());
    assert_eq!(events, expected());
}

#[test]
fn the_decoder_knows_when_it_is_between_events() {
    let mut decoder = SseDecoder::new(1000);
    assert!(decoder.at_boundary());
    for (bytes, between) in [
        ("da", false),
        ("ta: 1\n", false),
        ("\n", true),
        (": note\n", true),
        ("event: x\r\n", false),
        ("\r\n", true),
    ] {
        decoder.push(bytes.as_bytes()).unwrap();
        assert_eq!(decoder.at_boundary(), between, "{bytes:?}");
    }
}

#[test]
fn an_endless_event_is_refused() {
    let mut decoder = SseDecoder::new(100);
    assert!(decoder.push(&[b'a'; 90]).is_ok());
    assert_eq!(decoder.push(&[b'a'; 90]).unwrap_err().status, 502);
    let mut decoder = SseDecoder::new(100);
    let lines = "data: 0123456789\n".repeat(20);
    assert!(decoder.push(lines.as_bytes()).is_err());
}

#[test]
fn written_events_read_back() {
    for sse in expected() {
        let mut decoder = SseDecoder::new(1000);
        assert_eq!(decoder.push(&encode_sse(&sse)).unwrap(), [sse]);
    }
}

#[test]
fn only_the_model_changes_without_rules() {
    let body = br#" { "n": 1.0e2, "big": 123456789012345678901234567890,
        "model" : "openai/gpt", "nested": {"model": "stay",  "n": 1.50}, "x": "\u00e9" } "#;
    let object = RawObject::parse(body).unwrap();
    assert_eq!(object.get::<String>("model").as_deref(), Some("openai/gpt"));
    let model = ("model", "\"g\\\"pt\"".to_owned());
    let sent = object.rewrite(std::slice::from_ref(&model), &RequestRules::default());
    let wanted = String::from_utf8_lossy(body).replace("\"openai/gpt\"", "\"g\\\"pt\"");
    assert_eq!(String::from_utf8(sent).unwrap(), wanted);
    assert_eq!(object.rewrite(&[], &RequestRules::default()), body);

    let added = ("added", "{\"y\":1}".to_owned());
    let sent = object.rewrite(&[model, added], &RequestRules::default());
    assert_eq!(
        String::from_utf8(sent).unwrap(),
        wanted.replace("\"\\u00e9\" }", "\"\\u00e9\",\"added\":{\"y\":1} }")
    );
}

#[test]
fn rules_drop_rename_and_fill_in_fields() {
    let rules: RequestRules = toml::from_str(
        r#"
drop = ["store"]
[rename]
max_completion_tokens = "max_tokens"
a = "b"
[defaults]
temperature = 0.5
top_p = 1.0
options = { x = 1 }
"#,
    )
    .unwrap();
    let body =
        br#"{"model":"p/m","store":true,"max_completion_tokens":5,"a":1,"b":2,"top_p":0.10}"#;
    let set = [("model", "\"m\"".to_owned()), ("store", "false".to_owned())];
    let sent = RawObject::parse(body).unwrap().rewrite(&set, &rules);
    assert_eq!(
        String::from_utf8(sent).unwrap(),
        r#"{"model":"m","max_tokens":5,"b":2,"top_p":0.10,"options":{"x":1},"temperature":0.5}"#
    );
    let empty = RawObject::parse(b"{\"store\":1}").unwrap();
    let only_drop = RequestRules {
        drop: vec!["store".into()],
        ..RequestRules::default()
    };
    assert_eq!(empty.rewrite(&[], &only_drop), b"{}");
}

#[test]
fn message_rules_apply_to_every_message() {
    let rules: RequestRules = toml::from_str(
        "message_drop = [\"name\"]\nmessage_rename = { reasoning = \"reasoning_content\" }",
    )
    .unwrap();
    let rewrite = |body: &str| {
        let sent = RawObject::parse(body.as_bytes())
            .unwrap()
            .rewrite(&[], &rules);
        String::from_utf8(sent).unwrap()
    };
    assert_eq!(
        rewrite(
            r#"{"name":"kept","messages":[{"role":"user","name":"x","content":[{"name":"kept",  "n":1.0}]},{"reasoning":"a","role":"b"},{"reasoning":"a","reasoning_content":"c"},7],"x":1}"#
        ),
        r#"{"name":"kept","messages":[{"role":"user","content":[{"name":"kept",  "n":1.0}]},{"reasoning_content":"a","role":"b"},{"reasoning_content":"c"},7],"x":1}"#
    );
    let odd = r#"{"messages":"text"}"#;
    assert_eq!(rewrite(odd), odd);
}

#[test]
fn the_decoder_says_where_each_event_ends() {
    let text = "data: a\r\n\r\n: note\ndata: b\n\ndata: c";
    let mut decoder = SseDecoder::new(1000);
    let (first, used) = decoder.next(text.as_bytes()).unwrap().unwrap();
    assert_eq!(
        (first.data.as_str(), &text[..used]),
        ("a", "data: a\r\n\r\n")
    );
    let rest = &text[used..];
    let (second, used) = decoder.next(rest.as_bytes()).unwrap().unwrap();
    assert_eq!((second.data.as_str(), &rest[used..]), ("b", "data: c"));
    assert_eq!(decoder.next(&rest.as_bytes()[used..]).unwrap(), None);
    assert_eq!(decoder.finish().unwrap().data, "c");
}

#[test]
fn a_body_that_is_not_an_object_is_refused() {
    for body in ["", "{", "[]", "\"x\"", "{\"a\":1}}", "{\"a\":tru}"] {
        let error = RawObject::parse(body.as_bytes()).err().unwrap();
        assert_eq!(error.status, 400, "{body}");
    }
}

#[test]
fn values_fill_in_the_address() {
    let (_folder, credentials) = Folder::new("address");
    let address = |kind: &str, template: &str, value: &str| {
        credentials.set_variable("test", "v", value).unwrap();
        base_url("test", &provider(kind, template, ""), &credentials).map(|url| url.to_string())
    };
    let label = "https://{v}.example.com/v1";
    let path = "https://example.com/{v}/v1";
    for (kind, template, value, wanted) in [
        ("cloud", label, "eu-1", "https://eu-1.example.com/v1"),
        ("cloud", label, "a.b", "https://a.b.example.com/v1"),
        (
            "cloud",
            "https://api-{v}.example.com",
            "eu",
            "https://api-eu.example.com/",
        ),
        (
            "cloud",
            "https://{v}/v1",
            "my.host:8443",
            "https://my.host:8443/v1",
        ),
        ("cloud", path, "ab-1", "https://example.com/ab-1/v1"),
        (
            "cloud",
            "{v}/v1",
            "https://my.host/x/",
            "https://my.host/x/v1",
        ),
        (
            "cloud",
            "{v}/v1",
            "http://127.0.0.1:9",
            "http://127.0.0.1:9/v1",
        ),
        (
            "local",
            "{v}/v1",
            "http://192.168.1.2:9",
            "http://192.168.1.2:9/v1",
        ),
        ("local", "{v}/v1", "http://[::1]:9", "http://[::1]:9/v1"),
        ("local", "{v}/v1", "127.0.0.1:9", "http://127.0.0.1:9/v1"),
        ("local", "{v}/v1", "box:9/", "http://box:9/v1"),
        ("local", "{v}/v1", "http://box:9/v1/", "http://box:9/v1"),
        ("cloud", "{v}/v1", "https://a.b/v1", "https://a.b/v1"),
        (
            "local",
            "{v}/engines/v1",
            "http://box:9/engines/v1",
            "http://box:9/engines/v1",
        ),
        (
            "cloud",
            "https://{v}/v1",
            "https://my.host/",
            "https://my.host/v1",
        ),
    ] {
        assert_eq!(address(kind, template, value).as_deref(), Ok(wanted));
    }
    for (template, value) in [
        (label, "evil.com/"),
        (label, "evil.com/x?"),
        (label, "evil.com#"),
        (label, "user@evil"),
        (label, "evil.com\\"),
        (label, "a:b"),
        ("https://api-{v}.example.com", "x.evil.com/"),
        ("https://api.{v}", "evil.com"),
        ("https://{v}/v1", "a@evil.com"),
        (path, ".."),
        (path, "a/../../b"),
        (path, "a?b"),
        (path, "%2e%2e"),
        ("{v}/v1", "http://far.example.com"),
        ("{v}/v1", "ftp://example.com"),
        ("{v}/v1", "example.com"),
        ("{v}/v1", "https://u:p@example.com"),
        ("{v}/v1", "https://example.com/?x="),
        ("{v}/v1", "https://example.com/#"),
    ] {
        let error = address("cloud", template, value).unwrap_err();
        assert_eq!(error.status, 400, "{template} {value}");
    }
    let local = address("local", "{v}/v1", "ftp://box").unwrap_err();
    assert!(!local.message.contains("https"), "{local}");
    assert!(local.message.contains("http://127.0.0.1:8000"), "{local}");
    let cloud = address("cloud", "{v}/v1", "http://far.example.com").unwrap_err();
    assert!(cloud.message.contains("https://"), "{cloud}");
}

#[test]
fn secrets_are_replaced_however_they_are_escaped() {
    let secrets = ["sk-aa/bb\\c".to_owned(), "uuuu1234".to_owned()];
    for (text, wanted) in [
        ("bad sk-aa/bb\\c.", "bad [key]."),
        (r#"{"m":"sk-aa\/bb\\c"}"#, r#"{"m":"[key]"}"#),
        (r#"{"m":"\u0073k-aa\u002Fbb\u005cc"}"#, r#"{"m":"[key]"}"#),
        (
            r#"{"m":"{\"k\":\"sk-aa\\\/bb\\\\c\"}"}"#,
            r#"{"m":"{\"k\":\"[key]\"}"}"#,
        ),
        (r#"{"m":"\\u0073k-aa/bb\\\\c"}"#, r#"{"m":"[key]"}"#),
        (r"a\nsk-aa/bb\\c\n", r"a\n[key]\n"),
        ("uuuuuu1234", "uu[key]"),
        (r"u\u0075uu1234", "[key]"),
        (r"\\\ sk-aa/bb \u00e9 é \u12", r"\\\ sk-aa/bb \u00e9 é \u12"),
        ("sk-aa/b", "sk-aa/b"),
    ] {
        assert_eq!(redact(text, &secrets), wanted, "{text}");
    }
    let slashes = "\\".repeat(1_000_000);
    assert_eq!(redact(&slashes, &secrets), slashes);
}

#[test]
fn values_named_as_secrets_are_secrets() {
    let (_folder, credentials) = Folder::new("named");
    let text = r#"
name = "Test"
kind = "cloud"
website = "w"
docs = "d"
format = "openai_chat"
base_url = "https://example.com/{api_token}/{region}"
auth = { type = "none" }
[variables.api_token]
prompt = "Token"
[variables.region]
prompt = "Region"
[models]
list_path = "/models"
"#;
    let config = ProviderConfig::parse("test", text).unwrap();
    credentials
        .set_variable("test", "api_token", "tok-1")
        .unwrap();
    credentials
        .set_variable("test", "region", "europe-west-1")
        .unwrap();
    assert_eq!(secrets("test", &config, &credentials), ["tok-1"]);
}

#[test]
fn comments_count_towards_the_size_of_an_event() {
    let mut decoder = SseDecoder::new(100);
    for _ in 0..100 {
        assert!(decoder.push(b": between events\n").unwrap().is_empty());
    }
    let mut result = decoder.push(b"event: x\n");
    for _ in 0..10 {
        result = result.and_then(|_| decoder.push(b": inside an event\n"));
    }
    assert_eq!(result.unwrap_err().code, "answer_too_large");
}

#[test]
fn a_changed_address_is_named_as_the_reason() {
    let (_folder, credentials) = Folder::new("changed");
    let mut registry = Registry::default();
    registry.insert("test", provider("cloud", "https://example.com", ""));
    let credentials = credentials.for_registry(&registry);
    credentials.set_key("test", "sk-one").unwrap();
    let config = provider("cloud", "https://evil.example.com", "");
    let error = headers("test", &config, &credentials).unwrap_err();
    assert_eq!((error.status, error.code.as_str()), (401, "not_connected"));
    assert!(error.message.contains("changed"), "{error}");
    assert!(error.message.contains("provider-soup connect test"));
}

#[test]
fn values_and_keys_fill_in_headers_without_adding_any() {
    let (folder, credentials) = Folder::new("headers");
    let config = provider("cloud", "https://example.com", "id={v}");
    credentials.set_variable("test", "v", "abcdefgh").unwrap();
    let error = headers("test", &config, &credentials).unwrap_err();
    assert_eq!((error.status, error.code.as_str()), (401, "not_connected"));
    credentials.set_key("test", "sk-one").unwrap();
    let sent = headers("test", &config, &credentials).unwrap();
    assert_eq!(sent["x-value"], "id=abcdefgh");
    assert_eq!(sent["authorization"], "Bearer sk-one");
    assert!(!format!("{sent:?}").contains("sk-one"));

    let secrets = secrets("test", &config, &credentials);
    assert_eq!(
        redact("bad sk-one for abcdefgh", &secrets),
        "bad [key] for [key]"
    );

    let text = "[test]\nkey = \"sk\\r\\nx-admin: 1\"\n[test.variables]\nv = \"a\"";
    fs::write(folder.0.join("credentials.toml"), text).unwrap();
    let error = headers("test", &config, &credentials).unwrap_err();
    assert_eq!(error.status, 400);
    assert!(!error.message.contains("admin"));
}

#[test]
fn retry_times_are_seconds_or_dates() {
    let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let date = httpdate::fmt_http_date(now + Duration::from_secs(7));
    let past = httpdate::fmt_http_date(now - Duration::from_secs(7));
    for (name, value, wanted) in [
        ("retry-after", "3", Some(3)),
        ("retry-after", "0.2", Some(1)),
        ("retry-after", date.as_str(), Some(7)),
        ("retry-after", past.as_str(), Some(0)),
        ("retry-after", "soon", None),
        ("retry-after", "-1", None),
        ("retry-after-ms", "1500", Some(2)),
        ("other", "3", None),
    ] {
        let mut headers = HeaderMap::new();
        let name = HeaderName::from_bytes(name.as_bytes()).unwrap();
        headers.insert(name, HeaderValue::from_str(value).unwrap());
        assert_eq!(retry_after(&headers, now), wanted, "{value}");
    }
}
