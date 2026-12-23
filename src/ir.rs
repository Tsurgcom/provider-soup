//! The neutral request and event types every API format converts to and from.

use crate::config::Format;
use serde_json::{Map, Value};

/// Opaque data a provider attaches to thinking or a tool call and wants back unchanged. Only
/// providers speaking the format it came from understand it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    /// The format of the provider that made it.
    pub origin: Format,
    /// The data, as the provider sent it.
    pub data: String,
}

const FOREIGN: &str = "soup-sig:";

impl Signature {
    /// The text to give a client that speaks `client`. A signature from another format is
    /// marked, so that it is recognised when the client sends it back.
    pub fn to_wire(&self, client: Format) -> String {
        if self.origin == client {
            return self.data.clone();
        }
        format!("{FOREIGN}{}:{}", self.origin.as_str(), self.data)
    }

    /// Reads what [`Signature::to_wire`] wrote for a client that speaks `client`. Unmarked
    /// text belongs to the client's own format.
    pub fn from_wire(client: Format, text: &str) -> Self {
        let marked = text
            .strip_prefix(FOREIGN)
            .and_then(|rest| rest.split_once(':'))
            .and_then(|(origin, data)| Some((Format::from_name(origin)?, data)));
        match marked {
            Some((origin, data)) => Self {
                origin,
                data: data.into(),
            },
            None => Self {
                origin: client,
                data: text.into(),
            },
        }
    }

    /// The data, when a provider speaking `format` can accept it.
    pub fn for_provider(&self, format: Format) -> Option<&str> {
        (self.origin == format).then_some(self.data.as_str())
    }
}

/// A model request, whatever API it arrived in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
    /// The provider's model ID, without the provider prefix.
    pub model: String,
    /// System and developer instructions, in order.
    pub system: Vec<String>,
    /// The conversation, oldest first.
    pub messages: Vec<Message>,
    /// The tools the model may call.
    pub tools: Vec<Tool>,
    /// Which tool the model must use.
    pub tool_choice: Option<ToolChoice>,
    /// Whether several tools may be called at once.
    pub parallel_tool_calls: Option<bool>,
    /// The most tokens to generate.
    pub max_output_tokens: Option<u64>,
    /// Sampling temperature.
    pub temperature: Option<f64>,
    /// Nucleus sampling.
    pub top_p: Option<f64>,
    /// Sampling from the most likely tokens only.
    pub top_k: Option<u64>,
    /// The sampling seed.
    pub seed: Option<i64>,
    /// How much to avoid tokens already used.
    pub presence_penalty: Option<f64>,
    /// How much to avoid tokens by how often they were used.
    pub frequency_penalty: Option<f64>,
    /// Text that ends the output.
    pub stop: Vec<String>,
    /// How hard to think, such as `low` or `high`.
    pub reasoning_effort: Option<String>,
    /// How much of the thinking to show, such as `auto` or `detailed`.
    pub reasoning_summary: Option<String>,
    /// The JSON the answer must be.
    pub output_schema: Option<OutputSchema>,
    /// Whether the client asked for a stream.
    pub stream: bool,
    /// Fields with no neutral meaning, kept only when both sides speak the same format.
    pub extra: Map<String, Value>,
}

/// A required output shape.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputSchema {
    /// The schema's name.
    pub name: String,
    /// The JSON schema, or none when any JSON object will do.
    pub schema: Option<Value>,
    /// Whether the provider must enforce it exactly.
    pub strict: bool,
}

/// Who a message is from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The person or program using the model; also carries tool results.
    User,
    /// The model.
    Assistant,
    /// Instructions given partway through the conversation. Instructions before the first
    /// message belong in [`Request::system`].
    Developer,
}

/// One message.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    /// Who it is from.
    pub role: Role,
    /// Its content, in order.
    pub parts: Vec<Part>,
}

/// One piece of a message.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    /// Plain text.
    Text(String),
    /// An image or file by URL.
    MediaUrl {
        /// The MIME type, when known.
        mime: Option<String>,
        /// The address.
        url: String,
        /// The file's name.
        name: Option<String>,
        /// How closely to look at an image, such as `low` or `high`.
        detail: Option<String>,
    },
    /// An image or file sent inline.
    Media {
        /// The MIME type.
        mime: String,
        /// The content, base64-encoded.
        data: String,
        /// The file's name.
        name: Option<String>,
        /// How closely to look at an image, such as `low` or `high`.
        detail: Option<String>,
    },
    /// The model's thinking, with what a provider needs to accept it back.
    Reasoning {
        /// The readable text, possibly empty.
        text: String,
        /// The provider's signature or encrypted content.
        signature: Option<Signature>,
    },
    /// A tool call by the model.
    ToolCall {
        /// The call's ID.
        id: String,
        /// The tool's name.
        name: String,
        /// The arguments, as JSON text.
        arguments: String,
        /// Opaque data the provider wants back with the call.
        signature: Option<Signature>,
    },
    /// A tool's result.
    ToolResult {
        /// The call it answers.
        id: String,
        /// The result.
        content: Vec<Part>,
        /// Whether the tool failed.
        is_error: bool,
    },
}

/// A tool the model may call.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    /// The name.
    pub name: String,
    /// What it does.
    pub description: Option<String>,
    /// The JSON schema of its arguments.
    pub parameters: Value,
    /// Whether arguments must match the schema exactly.
    pub strict: Option<bool>,
}

/// Which tool the model must use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides.
    Auto,
    /// No tools.
    None,
    /// Some tool.
    Required,
    /// This tool.
    Named(String),
}

/// Why the model stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// It finished.
    End,
    /// It reached a stop sequence.
    StopSequence,
    /// It reached the output limit.
    Length,
    /// It called tools.
    ToolCalls,
    /// The provider withheld the answer.
    ContentFilter,
}

/// Token counts. `input` includes `cache_read` and `cache_write`; `output` includes
/// `reasoning`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// All input tokens.
    pub input: u64,
    /// Input tokens read from a cache.
    pub cache_read: u64,
    /// Input tokens written to a cache.
    pub cache_write: u64,
    /// All output tokens.
    pub output: u64,
    /// Output tokens spent thinking.
    pub reasoning: u64,
}

/// One step of an answer. Every answer, streamed or not, is a sequence of these: `Start`,
/// then content, then `Finish`, or `Error` at any point as the last event.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The answer began.
    Start {
        /// The provider's ID for it.
        id: String,
        /// The model that answers.
        model: String,
    },
    /// More text.
    Text(String),
    /// More thinking.
    Reasoning(String),
    /// The signature of the thinking just finished.
    ReasoningSignature(Signature),
    /// A tool call began.
    ToolCallStart {
        /// Its position among this answer's calls, from 0.
        index: usize,
        /// Its ID.
        id: String,
        /// The tool.
        name: String,
        /// Opaque data to send back with the call.
        signature: Option<Signature>,
    },
    /// More of a tool call's arguments, as JSON text.
    ToolCallArguments {
        /// The call's position.
        index: usize,
        /// The text.
        delta: String,
    },
    /// An image or other file made by the model.
    Media {
        /// The MIME type.
        mime: String,
        /// The content, base64-encoded.
        data: String,
    },
    /// The answer is complete.
    Finish {
        /// Why it stopped.
        reason: StopReason,
        /// The stop sequence it reached.
        stop_sequence: Option<String>,
        /// The provider's explanation, such as why it withheld the answer.
        detail: Option<String>,
        /// What it used, when the provider said.
        usage: Option<Usage>,
    },
    /// The provider failed.
    Error(crate::error::Error),
}
