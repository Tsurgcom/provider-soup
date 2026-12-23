use provider_soup::config::Format;
use provider_soup::ir::Signature;

#[test]
fn a_foreign_signature_survives_a_client_and_never_reaches_the_wrong_provider() {
    let made = Signature {
        origin: Format::Gemini,
        data: "a:b/c==".into(),
    };
    let wire = made.to_wire(Format::AnthropicMessages);
    let back = Signature::from_wire(Format::AnthropicMessages, &wire);
    assert_eq!(back, made);
    assert_eq!(back.for_provider(Format::Gemini), Some("a:b/c=="));
    assert_eq!(back.for_provider(Format::AnthropicMessages), None);
}

#[test]
fn an_unmarked_signature_belongs_to_the_clients_format() {
    let own = Signature::from_wire(Format::OpenaiResponses, "rs_1:xyz");
    assert_eq!(own.origin, Format::OpenaiResponses);
    assert_eq!(own.to_wire(Format::OpenaiResponses), "rs_1:xyz");
}
