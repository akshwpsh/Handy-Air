use crate::settings::{PostProcessApiFormat, PostProcessProvider};
use log::{debug, error, info};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE, REFERER, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::error::Error as StdError;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

#[derive(Debug, Serialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct JsonSchema {
    name: String,
    strict: bool,
    schema: Value,
}

#[derive(Debug, Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    format_type: String,
    json_schema: JsonSchema,
}

#[derive(Debug, Serialize, Clone, Default, PartialEq)]
struct ReasoningConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exclude: Option<bool>,
}

/// Request fields used to ask an endpoint to skip reasoning/thinking.
/// Providers disagree on the field name and accepted values, so at most one of
/// these is set per request (see `reasoning_disable_params`).
#[derive(Debug, Serialize, Clone, Default, PartialEq)]
struct ReasoningParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<ReasoningConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Value>,
}

impl ReasoningParams {
    fn is_empty(&self) -> bool {
        self.reasoning_effort.is_none() && self.reasoning.is_none() && self.thinking.is_none()
    }
}

/// Pick the reasoning-disable request fields an endpoint understands.
/// Unknown endpoints get the common OpenAI-style field; if they reject it,
/// the request is retried without it (see `send_chat_completion_with_schema`).
fn reasoning_disable_params(provider: &PostProcessProvider) -> ReasoningParams {
    let base_url = provider.base_url.to_lowercase();
    if base_url.contains("api.deepseek.com") {
        // DeepSeek rejects reasoning_effort "none" and uses its own field:
        // https://api-docs.deepseek.com/guides/thinking_mode
        ReasoningParams {
            thinking: Some(serde_json::json!({ "type": "disabled" })),
            ..Default::default()
        }
    } else if provider.id == "openrouter" {
        // OpenRouter nested object; exclude:true also keeps reasoning text out
        // of the response so it can't pollute structured-output JSON parsing
        ReasoningParams {
            reasoning: Some(ReasoningConfig {
                effort: Some("none".to_string()),
                exclude: Some(true),
            }),
            ..Default::default()
        }
    } else {
        // Groq lands here too, deliberately. Its `reasoning_format: "hidden"`
        // only hides the thinking - the model still generates it and still
        // spends the completion budget, so the answer gets cut off (measured on
        // qwen/qwen3.6-27b: 2048 tokens burnt, `finish_reason: length`, empty
        // content). `reasoning_effort: "none"` actually stops it thinking and
        // answers the same request in ~51 tokens.
        ReasoningParams {
            reasoning_effort: Some("none".to_string()),
            ..Default::default()
        }
    }
}

/// Optional request fields that not every OpenAI-compatible endpoint accepts.
/// A request that carries one may be refused with a 400/422 just for that.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum OptionalField {
    /// The reasoning-disable fields (see `reasoning_disable_params`).
    Reasoning,
    Temperature,
}

/// Fields an endpoint (base_url|model) rejected. Remembered for the lifetime of
/// the process so every dictation after the first leaves them out and skips
/// the doomed attempt.
fn field_rejections() -> &'static Mutex<HashSet<(String, OptionalField)>> {
    static REJECTED: OnceLock<Mutex<HashSet<(String, OptionalField)>>> = OnceLock::new();
    REJECTED.get_or_init(|| Mutex::new(HashSet::new()))
}

fn endpoint_key(provider: &PostProcessProvider, model: &str) -> String {
    format!("{}|{}", provider.base_url.trim_end_matches('/'), model)
}

fn is_known_rejected(key: &str, field: OptionalField) -> bool {
    field_rejections()
        .lock()
        .map(|set| set.contains(&(key.to_string(), field)))
        .unwrap_or(false)
}

fn remember_rejection(key: &str, field: OptionalField) {
    if let Ok(mut set) = field_rejections().lock() {
        set.insert((key.to_string(), field));
    }
}

/// What to leave out, in order, after a 400/422 to a request that carried
/// `sent` (listed in the order they should go). Each field is dropped on its own
/// first, so a single rejected field is found and only it is left out from then
/// on; dropping all of them comes last, for an endpoint that rejects each one.
fn retry_plan(sent: &[OptionalField]) -> Vec<Vec<OptionalField>> {
    let mut plan: Vec<Vec<OptionalField>> = sent.iter().map(|field| vec![*field]).collect();
    if sent.len() > 1 {
        plan.push(sent.to_vec());
    }
    plan
}

fn is_field_rejection(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 400 | 422)
}

/// Fewest completion tokens an answer is allowed, so a one-word dictation
/// still leaves room for a sentence-long rewrite.
const MIN_ANSWER_TOKENS: u32 = 256;
/// Most completion tokens an answer is allowed, however long the dictation.
const MAX_ANSWER_TOKENS: u32 = 4096;

/// How many completion tokens to allow the answer to a post-processing request
/// about `transcription`.
///
/// Groq checks the output a request may produce against the organization's
/// output-tokens-per-minute limit before the model runs. Sent with no cap, a
/// 112-character dictation was refused with a 429 for "requesting" 1041 of the
/// free tier's 1000. The answer is a rewrite of the transcription, so the cap
/// is sized from it: two tokens per character leaves room for a script that
/// tokenizes poorly, or for an answer a little longer than what was said
/// (English takes about a quarter of a token per character). An answer that
/// still runs out is cut off and rejected, so the transcription is pasted as is.
pub fn answer_token_budget(transcription: &str) -> u32 {
    let chars = u32::try_from(transcription.chars().count()).unwrap_or(u32::MAX);
    chars
        .saturating_mul(2)
        .clamp(MIN_ANSWER_TOKENS, MAX_ANSWER_TOKENS)
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
    #[serde(flatten)]
    reasoning: ReasoningParams,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
}

impl ChatCompletionRequest {
    /// The optional fields this request carries, in the order a retry drops
    /// them. Temperature goes first: skipping reasoning matters more (it keeps
    /// a reasoning model from spending its whole budget thinking), so that is
    /// kept for as long as possible.
    fn optional_fields(&self) -> Vec<OptionalField> {
        let mut fields = Vec::new();
        if self.temperature.is_some() {
            fields.push(OptionalField::Temperature);
        }
        if !self.reasoning.is_empty() {
            fields.push(OptionalField::Reasoning);
        }
        fields
    }
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessageResponse,
    /// "length" means the model hit the completion-token ceiling mid-answer.
    /// Absent on endpoints that omit it, which is treated as "not truncated".
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatMessageResponse {
    content: Option<String>,
}

/// Output budget for Anthropic Messages requests, where `max_tokens` is
/// required. Ample for a cleaned-up dictation.
const ANTHROPIC_MAX_TOKENS: u32 = 4096;

#[derive(Debug, Serialize)]
struct AnthropicMessagesRequest {
    model: String,
    max_tokens: u32,
    messages: Vec<ChatMessage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesResponse {
    content: Vec<AnthropicContentBlock>,
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum AnthropicContentBlock {
    Text {
        text: String,
    },
    /// Thinking and any other non-text blocks
    #[serde(other)]
    Other,
}

impl AnthropicMessagesResponse {
    fn into_text(self) -> Option<String> {
        let text: String = self
            .content
            .into_iter()
            .filter_map(|block| match block {
                AnthropicContentBlock::Text { text } => Some(text),
                AnthropicContentBlock::Other => None,
            })
            .collect();
        (!text.is_empty()).then_some(text)
    }
}

/// Build headers for API requests based on provider type
fn build_headers(provider: &PostProcessProvider, api_key: &str) -> Result<HeaderMap, String> {
    let mut headers = HeaderMap::new();

    // Common headers
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    headers.insert(
        REFERER,
        HeaderValue::from_static("https://github.com/cjpais/Handy"),
    );
    headers.insert(
        USER_AGENT,
        HeaderValue::from_static("Handy/1.0 (+https://github.com/cjpais/Handy)"),
    );
    headers.insert("X-Title", HeaderValue::from_static("Handy"));

    // Provider-specific auth headers
    if !api_key.is_empty() {
        if provider.api_format == PostProcessApiFormat::Anthropic {
            headers.insert(
                "x-api-key",
                HeaderValue::from_str(api_key)
                    .map_err(|e| format!("Invalid API key header value: {}", e))?,
            );
            headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        } else {
            headers.insert(
                AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {}", api_key))
                    .map_err(|e| format!("Invalid authorization header value: {}", e))?,
            );
        }
    }

    Ok(headers)
}

/// HTTP client with provider-specific headers. The headers are set per
/// request, so every instance can share one connection pool and consecutive
/// requests reuse an open connection instead of a new TCP + TLS handshake.
struct ProviderClient {
    client: &'static reqwest::Client,
    headers: HeaderMap,
}

impl ProviderClient {
    fn post(&self, url: &str) -> reqwest::RequestBuilder {
        self.client.post(url).headers(self.headers.clone())
    }

    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        self.client.get(url).headers(self.headers.clone())
    }
}

/// Whether the URL points at this machine. reqwest has no built-in proxy
/// bypass for loopback, so a system proxy would otherwise capture requests to
/// a local server.
fn is_loopback(url: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(url) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.to_ascii_lowercase();
    host == "localhost"
        || host.ends_with(".localhost")
        || host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Process-wide clients, one that follows the system proxy and one that
/// connects directly for loopback providers. A short idle timeout and TCP
/// keepalive keep the pool from handing out connections that died during sleep
/// or a network change.
fn shared_client(base_url: &str) -> Result<&'static reqwest::Client, String> {
    static PROXIED: OnceLock<reqwest::Client> = OnceLock::new();
    static DIRECT: OnceLock<reqwest::Client> = OnceLock::new();
    let direct = is_loopback(base_url);
    let cell = if direct { &DIRECT } else { &PROXIED };
    if let Some(client) = cell.get() {
        return Ok(client);
    }
    let mut builder = reqwest::Client::builder()
        .pool_idle_timeout(Duration::from_secs(30))
        .tcp_keepalive(Duration::from_secs(15))
        .connect_timeout(Duration::from_secs(10));
    if direct {
        builder = builder.no_proxy();
    }
    let client = builder
        .build()
        .map_err(|e| report_reqwest_error("Failed to build HTTP client", &e))?;
    Ok(cell.get_or_init(|| client))
}

/// Create an HTTP client with provider-specific headers
fn create_client(provider: &PostProcessProvider, api_key: &str) -> Result<ProviderClient, String> {
    Ok(ProviderClient {
        client: shared_client(&provider.base_url)?,
        headers: build_headers(provider, api_key)?,
    })
}

/// Format a bounded error source chain.
///
/// `reqwest::Error`'s Display implementation intentionally gives only a short
/// summary. Nested causes contain the useful transport details, such as a
/// certificate validation failure, an HTTP/2 error, or a connection reset.
/// Callers must skip source types whose Display text can quote payload data.
fn error_source_chain(error: &(dyn StdError + 'static)) -> Vec<String> {
    let mut causes = Vec::new();
    let mut source = error.source();

    // Defensive cap in case a third-party error exposes a cyclic source chain.
    for _ in 0..16 {
        let Some(cause) = source else {
            break;
        };
        causes.push(cause.to_string());
        source = cause.source();
    }

    causes
}

fn reqwest_error_kinds(error: &reqwest::Error) -> String {
    let mut kinds = Vec::new();

    if error.is_builder() {
        kinds.push("builder");
    }
    if error.is_connect() {
        kinds.push("connect");
    }
    if error.is_request() {
        kinds.push("request");
    }
    if error.is_redirect() {
        kinds.push("redirect");
    }
    if error.is_timeout() {
        kinds.push("timeout");
    }
    if error.is_status() {
        kinds.push("status");
    }
    if error.is_body() {
        kinds.push("body");
    }
    if error.is_decode() {
        kinds.push("decode");
    }
    if error.is_upgrade() {
        kinds.push("upgrade");
    }

    if kinds.is_empty() {
        "unknown".to_string()
    } else {
        kinds.join(", ")
    }
}

fn sanitized_url(url: &reqwest::Url) -> String {
    let mut url = url.clone();

    // Custom endpoints should not contain credentials or query-string tokens,
    // but omit them from diagnostics in case one does.
    let _ = url.set_username("");
    let _ = url.set_password(None);
    url.set_query(None);
    url.set_fragment(None);

    url.to_string()
}

pub(crate) fn sanitized_url_for_log(url: &str) -> String {
    reqwest::Url::parse(url)
        .map(|url| sanitized_url(&url))
        // Do not echo an invalid URL: the parse failure might have been caused
        // by sensitive data entered in the custom endpoint field.
        .unwrap_or_else(|_| "<invalid URL>".to_string())
}

pub(crate) fn report_reqwest_error(context: &str, error: &reqwest::Error) -> String {
    let kinds = reqwest_error_kinds(error);
    let url = error
        .url()
        .map(sanitized_url)
        .map(|url| format!(", url: {url}"))
        .unwrap_or_default();

    // serde_json's error text can quote values from a malformed response. That
    // response may contain transcription content, so retain the useful decode
    // classification but never put its nested source in logs or UI errors.
    let causes = if error.is_decode() {
        Vec::new()
    } else {
        error_source_chain(error)
    };
    let cause_details = if !causes.is_empty() {
        format!(": caused by: {}", causes.join(" -> "))
    } else if error.url().is_none() {
        // Reqwest's short Display text is safe when it cannot append a raw URL.
        format!(": {error}")
    } else {
        // The sanitized URL is already included above. Avoid formatting the
        // original error because its Display implementation includes the raw URL.
        String::new()
    };

    let details = format!("{context} (kind: {kinds}{url}){cause_details}");
    error!("{details}");
    details
}

/// Remove a reasoning block a model left in its answer.
///
/// Asking an endpoint to skip reasoning is the first line of defence, but not
/// every endpoint honours the request — a local Ollama model behind the custom
/// provider will happily ignore it. Whatever slips through would otherwise be
/// typed straight into the user's document, so a completed `<think>…</think>`
/// block is dropped here as well.
///
/// Only balanced blocks are removed. An unterminated `<think>` means the model
/// ran out of tokens mid-thought; there is no way to tell where an answer would
/// have started, and discarding everything would silently throw the user's
/// dictation away, so that text is left alone.
fn strip_reasoning_block(content: &str) -> String {
    const TAGS: [(&str, &str); 2] = [("<think>", "</think>"), ("<thinking>", "</thinking>")];

    let mut text = content.to_string();
    for (open, close) in TAGS {
        loop {
            let Some(start) = text.find(open) else { break };
            let Some(end) = text[start..].find(close) else {
                break;
            };
            let after = start + end + close.len();
            text.replace_range(start..after, "");
        }
    }

    if text.trim().is_empty() {
        // The whole answer was reasoning. Returning the original is no better,
        // but an empty string at least does not paste a thought process.
        return String::new();
    }
    text.trim().to_string()
}

/// Send a chat completion request to an OpenAI-compatible API
/// Returns Ok(Some(content)) on success, Ok(None) if response has no content,
/// or Err on actual errors (HTTP, parsing, etc.)
pub async fn send_chat_completion(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    prompt: String,
    disable_reasoning: bool,
    temperature: Option<f32>,
    max_completion_tokens: Option<u32>,
) -> Result<Option<String>, String> {
    if provider.api_format == PostProcessApiFormat::Anthropic {
        return send_anthropic_message(provider, api_key, model, prompt).await;
    }

    send_chat_completion_with_schema(
        provider,
        api_key,
        model,
        prompt,
        None,
        None,
        disable_reasoning,
        temperature,
        max_completion_tokens,
    )
    .await
}

/// Send a chat completion request with structured output support.
/// When json_schema is provided, uses structured outputs mode.
/// system_prompt is used as the system message when provided.
///
/// When disable_reasoning is set, the request carries the reasoning-disable
/// fields the endpoint is expected to understand, and `temperature`, when set,
/// is sent as is. Not every OpenAI-compatible endpoint accepts either (DeepSeek,
/// Gemini's compat layer and some OpenRouter upstreams reject the reasoning
/// fields; OpenAI's reasoning models reject a temperature other than 1). So a
/// 400/422 answer to such a request is retried without them (see
/// `retry_plan`), and whichever field was rejected is remembered per
/// (base_url, model) so later requests leave it out from the start.
///
/// `max_completion_tokens`, when set, caps the answer (see
/// `answer_token_budget`). It goes out only with the reasoning-disable fields:
/// a model left free to think spends the cap on thinking and its answer is
/// cut off, so when those fields are left out the cap is left out with them.
#[allow(clippy::too_many_arguments)]
pub async fn send_chat_completion_with_schema(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    user_content: String,
    system_prompt: Option<String>,
    json_schema: Option<Value>,
    disable_reasoning: bool,
    temperature: Option<f32>,
    max_completion_tokens: Option<u32>,
) -> Result<Option<String>, String> {
    let base_url = provider.base_url.trim_end_matches('/');
    let url = format!("{}/chat/completions", base_url);

    debug!(
        "Sending chat completion request to: {}",
        sanitized_url_for_log(&url)
    );

    let client = create_client(provider, &api_key)?;

    // Build messages vector
    let mut messages = Vec::new();

    // Add system prompt if provided
    if let Some(system) = system_prompt {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: system,
        });
    }

    // Add user message
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: user_content,
    });

    // Build response_format if schema is provided
    let response_format = json_schema.map(|schema| ResponseFormat {
        format_type: "json_schema".to_string(),
        json_schema: JsonSchema {
            name: "transcription_output".to_string(),
            strict: true,
            schema,
        },
    });

    let key = endpoint_key(provider, model);
    let reasoning = if disable_reasoning && !is_known_rejected(&key, OptionalField::Reasoning) {
        reasoning_disable_params(provider)
    } else {
        ReasoningParams::default()
    };
    let temperature = temperature.filter(|_| !is_known_rejected(&key, OptionalField::Temperature));
    let max_completion_tokens = max_completion_tokens.filter(|_| !reasoning.is_empty());
    if let Some(cap) = max_completion_tokens {
        debug!("Capping the answer at {} completion tokens", cap);
    }

    let mut request_body = ChatCompletionRequest {
        model: model.to_string(),
        messages,
        stream: false,
        response_format,
        reasoning,
        temperature,
        max_completion_tokens,
    };

    let mut response = client
        .post(&url)
        .json(&request_body)
        .send()
        .await
        .map_err(|e| report_reqwest_error("HTTP request failed", &e))?;
    let mut status = response.status();
    debug!(
        "Chat completion response received with status {} over {:?} from {}",
        status,
        response.version(),
        sanitized_url(response.url())
    );

    // A 400/422 on a request carrying optional fields is almost always the
    // endpoint rejecting one of them. Retry without them, following
    // `retry_plan`, and stop at the first answer that is not such a rejection.
    if is_field_rejection(status) {
        let sent_reasoning = request_body.reasoning.clone();
        let sent_temperature = request_body.temperature;
        let sent_cap = request_body.max_completion_tokens;
        for dropped in retry_plan(&request_body.optional_fields()) {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| report_reqwest_error("Failed to read rejection response", &e));
            info!(
                "Endpoint rejected request (status {}): {}. Retrying without {:?}",
                status, error_text, dropped
            );

            request_body.reasoning = if dropped.contains(&OptionalField::Reasoning) {
                ReasoningParams::default()
            } else {
                sent_reasoning.clone()
            };
            request_body.temperature =
                sent_temperature.filter(|_| !dropped.contains(&OptionalField::Temperature));
            request_body.max_completion_tokens =
                sent_cap.filter(|_| !dropped.contains(&OptionalField::Reasoning));
            response = client
                .post(&url)
                .json(&request_body)
                .send()
                .await
                .map_err(|e| report_reqwest_error("HTTP retry failed", &e))?;
            status = response.status();
            debug!(
                "Chat completion retry response received with status {} over {:?} from {}",
                status,
                response.version(),
                sanitized_url(response.url())
            );

            if status.is_success() {
                info!(
                    "Retry without {:?} succeeded; '{}' (model '{}') will leave them out from now on",
                    dropped,
                    sanitized_url_for_log(base_url),
                    model
                );
                for field in dropped {
                    remember_rejection(&key, field);
                }
                break;
            }
            if !is_field_rejection(status) {
                break;
            }
        }
    }

    if !status.is_success() {
        let error_text = response
            .text()
            .await
            .unwrap_or_else(|e| report_reqwest_error("Failed to read API error response", &e));
        return Err(format!(
            "API request failed with status {}: {}",
            status, error_text
        ));
    }

    let completion: ChatCompletionResponse = response
        .json()
        .await
        .map_err(|e| report_reqwest_error("Failed to parse API response", &e))?;

    let Some(choice) = completion.choices.into_iter().next() else {
        return Ok(None);
    };

    // A response cut off at the provider's output limit is incomplete; pasting
    // it would silently drop the end of the dictation (or, for structured
    // output, paste unparseable JSON).
    if choice.finish_reason.as_deref() == Some("length") {
        return Err("Response was truncated at the provider's output token limit".to_string());
    }

    Ok(choice
        .message
        .content
        .map(|content| strip_reasoning_block(&content)))
}

/// Send a single-prompt request to an Anthropic Messages API (`/messages`).
/// Used by every provider with the Anthropic format (the built-in Anthropic
/// provider and a custom provider set to it). None of them use structured
/// output, and thinking is off unless requested, so no reasoning fields are
/// needed.
async fn send_anthropic_message(
    provider: &PostProcessProvider,
    api_key: String,
    model: &str,
    prompt: String,
) -> Result<Option<String>, String> {
    let url = format!("{}/messages", provider.base_url.trim_end_matches('/'));

    debug!(
        "Sending Anthropic Messages request to: {}",
        sanitized_url_for_log(&url)
    );

    let request_body = AnthropicMessagesRequest {
        model: model.to_string(),
        max_tokens: ANTHROPIC_MAX_TOKENS,
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: prompt,
        }],
    };

    let response = create_client(provider, &api_key)?
        .post(&url)
        .json(&request_body)
        .send()
        .await
        .map_err(|e| report_reqwest_error("HTTP request failed", &e))?;
    let status = response.status();
    debug!(
        "Anthropic Messages response received with status {} over {:?} from {}",
        status,
        response.version(),
        sanitized_url(response.url())
    );

    if !status.is_success() {
        let error_text = response
            .text()
            .await
            .unwrap_or_else(|e| report_reqwest_error("Failed to read API error response", &e));
        return Err(format!(
            "API request failed with status {}: {}",
            status, error_text
        ));
    }

    let message: AnthropicMessagesResponse = response
        .json()
        .await
        .map_err(|e| report_reqwest_error("Failed to parse API response", &e))?;

    // A response cut off at the token budget is incomplete; pasting it would
    // silently drop the end of the dictation.
    if message.stop_reason.as_deref() == Some("max_tokens") {
        return Err(format!(
            "Response was truncated at the {} token limit",
            ANTHROPIC_MAX_TOKENS
        ));
    }

    Ok(message.into_text())
}

/// Fetch available models from an OpenAI-compatible API
/// Returns a list of model IDs
pub async fn fetch_models(
    provider: &PostProcessProvider,
    api_key: String,
) -> Result<Vec<String>, String> {
    let base_url = provider.base_url.trim_end_matches('/');
    let url = format!("{}/models", base_url);

    debug!("Fetching models from: {}", sanitized_url_for_log(&url));

    let client = create_client(provider, &api_key)?;

    let response = client
        .get(&url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .map_err(|e| report_reqwest_error("Failed to fetch models", &e))?;

    let status = response.status();
    debug!(
        "Model list response received with status {} over {:?} from {}",
        status,
        response.version(),
        sanitized_url(response.url())
    );
    if !status.is_success() {
        let error_text = response
            .text()
            .await
            .unwrap_or_else(|e| report_reqwest_error("Failed to read model list error", &e));
        return Err(format!(
            "Model list request failed ({}): {}",
            status, error_text
        ));
    }

    let parsed: serde_json::Value = response
        .json()
        .await
        .map_err(|e| report_reqwest_error("Failed to parse model list response", &e))?;

    let mut models = Vec::new();

    // Handle OpenAI format: { data: [ { id: "..." }, ... ] }
    if let Some(data) = parsed.get("data").and_then(|d| d.as_array()) {
        for entry in data {
            if let Some(id) = entry.get("id").and_then(|i| i.as_str()) {
                models.push(id.to_string());
            } else if let Some(name) = entry.get("name").and_then(|n| n.as_str()) {
                models.push(name.to_string());
            }
        }
    }
    // Handle array format: [ "model1", "model2", ... ]
    else if let Some(array) = parsed.as_array() {
        for entry in array {
            if let Some(model) = entry.as_str() {
                models.push(model.to_string());
            }
        }
    }

    Ok(models)
}

/// A local stand-in for an OpenAI-compatible endpoint, for tests that need a
/// real HTTP round trip. Each request's JSON body is recorded, and `respond`
/// picks the status line and body sent back for it.
#[cfg(test)]
pub(crate) mod test_server {
    use serde_json::Value;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    pub(crate) struct TestServer {
        pub(crate) base_url: String,
        pub(crate) requests: Arc<Mutex<Vec<Value>>>,
    }

    impl TestServer {
        pub(crate) fn requests(&self) -> Vec<Value> {
            self.requests.lock().unwrap().clone()
        }
    }

    /// A successful chat completion whose answer is `content`.
    pub(crate) fn completion(content: &str) -> String {
        serde_json::json!({
            "choices": [{ "message": { "content": content }, "finish_reason": "stop" }]
        })
        .to_string()
    }

    pub(crate) async fn serve<F>(respond: F) -> TestServer
    where
        F: Fn(&Value) -> (&'static str, String) + Send + Sync + 'static,
    {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);

        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let body = read_request_body(&mut stream).await;
                let json: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let (status, reply) = respond(&json);
                recorded.lock().unwrap().push(json);
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.shutdown().await;
            }
        });

        TestServer { base_url, requests }
    }

    /// Read the whole request, so the client is never cut off mid-upload.
    async fn read_request_body(stream: &mut TcpStream) -> Vec<u8> {
        let mut buf = Vec::new();
        let mut chunk = [0_u8; 4096];
        let header_end = loop {
            if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break end + 4;
            }
            match stream.read(&mut chunk).await {
                Ok(0) | Err(_) => return Vec::new(),
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
        let length = headers
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(0);
        while buf.len() < header_end + length {
            match stream.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        buf[header_end..buf.len().min(header_end + length)].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::test_server::{completion, serve, TestServer};
    use super::*;
    use std::fmt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[derive(Debug)]
    struct TestError {
        message: &'static str,
        source: Option<Box<TestError>>,
    }

    impl fmt::Display for TestError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(self.message)
        }
    }

    impl StdError for TestError {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            self.source
                .as_deref()
                .map(|source| source as &(dyn StdError + 'static))
        }
    }

    fn provider(id: &str, base_url: &str) -> PostProcessProvider {
        PostProcessProvider {
            id: id.to_string(),
            label: id.to_string(),
            base_url: base_url.to_string(),
            allow_base_url_edit: true,
            models_endpoint: None,
            supports_structured_output: false,
            api_format: PostProcessApiFormat::OpenAi,
        }
    }

    fn anthropic_format_provider(base_url: &str) -> PostProcessProvider {
        PostProcessProvider {
            api_format: PostProcessApiFormat::Anthropic,
            ..provider("custom", base_url)
        }
    }

    fn request_json(reasoning: ReasoningParams) -> Value {
        let request = ChatCompletionRequest {
            model: "test-model".to_string(),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
            }],
            stream: false,
            response_format: None,
            reasoning,
            temperature: None,
            max_completion_tokens: None,
        };
        serde_json::to_value(&request).unwrap()
    }

    async fn serve_one_response(status: &str, body: &str) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );

        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 2048];
            let _ = stream.read(&mut request).await.unwrap();
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        format!("http://{address}")
    }

    #[test]
    fn error_source_chain_includes_all_nested_causes() {
        let error = TestError {
            message: "request failed",
            source: Some(Box::new(TestError {
                message: "TLS handshake failed",
                source: Some(Box::new(TestError {
                    message: "unknown certificate authority",
                    source: None,
                })),
            })),
        };

        assert_eq!(
            error_source_chain(&error),
            vec!["TLS handshake failed", "unknown certificate authority"]
        );
    }

    #[test]
    fn log_url_sanitization_removes_credentials_and_tokens() {
        let url = "https://user:password@example.com/v1/models?api_key=secret#private";
        assert_eq!(sanitized_url_for_log(url), "https://example.com/v1/models");
    }

    #[test]
    fn loopback_base_urls_bypass_the_proxy() {
        for url in [
            "http://localhost:8080/v1",
            "http://LOCALHOST:8080/v1",
            "http://llm.localhost/v1",
            "http://127.0.0.1:8080/v1",
            "http://127.1.2.3/v1",
            "http://[::1]:8080/v1",
        ] {
            assert!(is_loopback(url), "{url} should be loopback");
        }
        for url in [
            "https://api.openai.com/v1",
            "http://192.168.1.5:8080/v1",
            "http://localhost.example.com/v1",
            "not a URL",
        ] {
            assert!(!is_loopback(url), "{url} should not be loopback");
        }
    }

    #[test]
    fn invalid_log_urls_are_not_echoed() {
        assert_eq!(
            sanitized_url_for_log("not a URL containing secret"),
            "<invalid URL>"
        );
    }

    #[tokio::test]
    async fn decode_error_does_not_echo_response_values() {
        let base_url =
            serve_one_response("200 OK", r#"{"choices":"PRIVATE TRANSCRIPTION CONTENT"}"#).await;
        let error = reqwest::get(base_url)
            .await
            .unwrap()
            .json::<ChatCompletionResponse>()
            .await
            .unwrap_err();

        let details = report_reqwest_error("Failed to parse API response", &error);
        assert!(details.contains("kind: decode"));
        assert!(!details.contains("PRIVATE TRANSCRIPTION CONTENT"));
    }

    #[tokio::test]
    async fn raw_error_url_is_not_reintroduced_without_a_source() {
        let base_url = serve_one_response("400 Bad Request", "bad request").await;
        let error = reqwest::get(format!(
            "{base_url}/private?api_key=SECRET_QUERY_TOKEN#private"
        ))
        .await
        .unwrap()
        .error_for_status()
        .unwrap_err();

        let details = report_reqwest_error("Request failed", &error);
        assert!(details.contains(&format!("url: {base_url}/private")));
        assert!(!details.contains("SECRET_QUERY_TOKEN"));
        assert!(!details.contains("#private"));
    }

    #[test]
    fn a_leaked_reasoning_block_never_reaches_the_document() {
        assert_eq!(
            strip_reasoning_block("<think>weigh the options</think>Cleaned text."),
            "Cleaned text."
        );
        assert_eq!(
            strip_reasoning_block(
                "<thinking>hmm</thinking>

Cleaned text."
            ),
            "Cleaned text."
        );
        // Several blocks, and text that merely mentions the word.
        assert_eq!(
            strip_reasoning_block("<think>a</think>One <think>b</think>two."),
            "One two."
        );
        assert_eq!(
            strip_reasoning_block("I think that is right."),
            "I think that is right."
        );
    }

    #[test]
    fn an_unterminated_reasoning_block_is_left_alone() {
        // Truncated mid-thought: there is no way to know where the answer would
        // have begun, and dropping it all would lose the user's dictation.
        let truncated = "<think>step one, step two";
        assert_eq!(strip_reasoning_block(truncated), truncated);
    }

    #[test]
    fn an_answer_that_is_only_reasoning_yields_nothing() {
        assert_eq!(strip_reasoning_block("<think>all of it</think>   "), "");
    }

    #[test]
    fn groq_is_asked_to_stop_thinking_not_merely_to_hide_it() {
        // Regression guard. `reasoning_format: "hidden"` suppresses the thinking
        // in the response but not its token cost, which truncated the answer.
        let params = reasoning_disable_params(&provider("groq", "https://api.groq.com/openai/v1"));
        let json = request_json(params);
        assert_eq!(json["reasoning_effort"], "none");
        assert!(json.get("reasoning_format").is_none());
    }

    #[test]
    fn a_cut_off_answer_is_rejected_rather_than_pasted() {
        let response: ChatCompletionResponse = serde_json::from_str(
            r#"{"choices":[{"message":{"content":"half a sen"},"finish_reason":"length"}]}"#,
        )
        .expect("response should parse");
        let choice = response.choices.first().expect("one choice");
        assert_eq!(choice.finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn a_missing_finish_reason_is_not_treated_as_truncation() {
        // Not every OpenAI-compatible endpoint sends the field.
        let response: ChatCompletionResponse =
            serde_json::from_str(r#"{"choices":[{"message":{"content":"done"}}]}"#)
                .expect("response should parse");
        let choice = response.choices.first().expect("one choice");
        assert!(choice.finish_reason.is_none());
    }

    #[test]
    fn requests_explicitly_disable_streaming() {
        let json = request_json(ReasoningParams::default());
        assert_eq!(json["stream"], false);
    }

    #[test]
    fn default_reasoning_params_serialize_to_no_fields() {
        let json = request_json(ReasoningParams::default());
        assert!(json.get("reasoning_effort").is_none());
        assert!(json.get("reasoning").is_none());
        assert!(json.get("thinking").is_none());
    }

    #[test]
    fn custom_provider_uses_top_level_reasoning_effort() {
        let params = reasoning_disable_params(&provider("custom", "http://localhost:11434/v1"));
        let json = request_json(params);
        assert_eq!(json["reasoning_effort"], "none");
        assert!(json.get("reasoning").is_none());
        assert!(json.get("thinking").is_none());
    }

    #[test]
    fn openrouter_uses_nested_reasoning_object() {
        let params =
            reasoning_disable_params(&provider("openrouter", "https://openrouter.ai/api/v1"));
        let json = request_json(params);
        assert!(json.get("reasoning_effort").is_none());
        assert_eq!(json["reasoning"]["effort"], "none");
        assert_eq!(json["reasoning"]["exclude"], true);
        assert!(json.get("thinking").is_none());
    }

    #[test]
    fn deepseek_base_url_uses_thinking_disabled() {
        let params = reasoning_disable_params(&provider("custom", "https://api.deepseek.com"));
        let json = request_json(params);
        assert!(json.get("reasoning_effort").is_none());
        assert!(json.get("reasoning").is_none());
        assert_eq!(json["thinking"]["type"], "disabled");
    }

    #[test]
    fn reasoning_params_is_empty_tracks_all_fields() {
        assert!(ReasoningParams::default().is_empty());
        assert!(!ReasoningParams {
            reasoning_effort: Some("none".to_string()),
            ..Default::default()
        }
        .is_empty());
        assert!(!ReasoningParams {
            thinking: Some(serde_json::json!({ "type": "disabled" })),
            ..Default::default()
        }
        .is_empty());
    }

    #[test]
    fn rejection_memo_is_keyed_by_base_url_and_model() {
        let deepseek = provider("custom", "https://api.deepseek.com/");
        let key = endpoint_key(&deepseek, "deepseek-chat");
        assert_eq!(key, "https://api.deepseek.com|deepseek-chat");
        assert!(!is_known_rejected(&key, OptionalField::Reasoning));
        remember_rejection(&key, OptionalField::Reasoning);
        assert!(is_known_rejected(&key, OptionalField::Reasoning));
        // Each field, and each model on the same endpoint, is tracked separately
        assert!(!is_known_rejected(&key, OptionalField::Temperature));
        assert!(!is_known_rejected(
            &endpoint_key(&deepseek, "other-model"),
            OptionalField::Reasoning
        ));
    }

    #[test]
    fn temperature_is_sent_only_when_set() {
        let mut request = ChatCompletionRequest {
            model: "test-model".to_string(),
            messages: Vec::new(),
            stream: false,
            response_format: None,
            reasoning: ReasoningParams::default(),
            temperature: Some(0.0),
            max_completion_tokens: None,
        };
        assert_eq!(serde_json::to_value(&request).unwrap()["temperature"], 0.0);
        request.temperature = None;
        assert!(serde_json::to_value(&request)
            .unwrap()
            .get("temperature")
            .is_none());
    }

    #[test]
    fn the_answer_budget_follows_the_transcription() {
        // Counted in characters, not bytes: Hangul is three bytes in UTF-8.
        let dictation = |chars: usize| "가".repeat(chars);
        assert_eq!(answer_token_budget(&dictation(300)), 600);
        // The 112-character dictation Groq refused for "requesting" 1041.
        assert_eq!(answer_token_budget(&dictation(112)), MIN_ANSWER_TOKENS);
        assert_eq!(answer_token_budget(""), MIN_ANSWER_TOKENS);
        assert_eq!(answer_token_budget(&dictation(10_000)), MAX_ANSWER_TOKENS);
    }

    #[test]
    fn each_field_is_dropped_alone_before_all_are() {
        use OptionalField::{Reasoning, Temperature};
        assert_eq!(
            retry_plan(&[Temperature, Reasoning]),
            vec![
                vec![Temperature],
                vec![Reasoning],
                vec![Temperature, Reasoning]
            ]
        );
        assert_eq!(retry_plan(&[Reasoning]), vec![vec![Reasoning]]);
        assert!(retry_plan(&[]).is_empty());
    }

    /// An endpoint that refuses, with a 400, any request carrying one of the
    /// `rejected` fields, and answers everything else.
    async fn rejecting(rejected: &'static [&'static str]) -> TestServer {
        serve(move |body| {
            if rejected.iter().any(|field| body.get(*field).is_some()) {
                (
                    "400 Bad Request",
                    r#"{"error":{"message":"Unsupported parameter"}}"#.to_string(),
                )
            } else {
                ("200 OK", completion("Cleaned text."))
            }
        })
        .await
    }

    /// Ask with reasoning disabled (sent as `reasoning_effort` to a custom
    /// endpoint) when `disable_reasoning`, and temperature 0.
    async fn ask(server: &TestServer, disable_reasoning: bool) -> Result<Option<String>, String> {
        send_chat_completion(
            &provider("custom", &server.base_url),
            String::new(),
            "test-model",
            "hi".to_string(),
            disable_reasoning,
            Some(0.0),
            None,
        )
        .await
    }

    /// Ask with a 300-token cap and no temperature, so reasoning is the only
    /// optional field a retry can drop.
    async fn ask_capped(
        server: &TestServer,
        disable_reasoning: bool,
    ) -> Result<Option<String>, String> {
        send_chat_completion(
            &provider("custom", &server.base_url),
            String::new(),
            "test-model",
            "hi".to_string(),
            disable_reasoning,
            None,
            Some(300),
        )
        .await
    }

    /// (reasoning sent, cap sent) for each request the server saw.
    fn caps_sent(server: &TestServer) -> Vec<(bool, Option<Value>)> {
        server
            .requests()
            .iter()
            .map(|body| {
                (
                    body.get("reasoning_effort").is_some(),
                    body.get("max_completion_tokens").cloned(),
                )
            })
            .collect()
    }

    /// (reasoning sent, temperature sent) for each request the server saw.
    fn fields_sent(server: &TestServer) -> Vec<(bool, bool)> {
        server
            .requests()
            .iter()
            .map(|body| {
                (
                    body.get("reasoning_effort").is_some(),
                    body.get("temperature").is_some(),
                )
            })
            .collect()
    }

    #[tokio::test]
    async fn a_rejected_temperature_is_dropped_and_reasoning_kept() {
        let server = rejecting(&["temperature"]).await;
        assert_eq!(ask(&server, true).await, Ok(Some("Cleaned text.".into())));
        assert_eq!(fields_sent(&server), [(true, true), (true, false)]);

        // Remembered: the next request leaves only temperature out.
        ask(&server, true).await.unwrap();
        assert_eq!(fields_sent(&server)[2..], [(true, false)]);
    }

    #[tokio::test]
    async fn rejected_reasoning_fields_are_dropped_and_temperature_kept() {
        let server = rejecting(&["reasoning_effort"]).await;
        assert_eq!(ask(&server, true).await, Ok(Some("Cleaned text.".into())));
        assert_eq!(
            fields_sent(&server),
            [(true, true), (true, false), (false, true)]
        );

        ask(&server, true).await.unwrap();
        assert_eq!(fields_sent(&server)[3..], [(false, true)]);
    }

    #[tokio::test]
    async fn an_endpoint_rejecting_both_fields_gets_neither() {
        let server = rejecting(&["reasoning_effort", "temperature"]).await;
        assert_eq!(ask(&server, true).await, Ok(Some("Cleaned text.".into())));
        assert_eq!(
            fields_sent(&server),
            [(true, true), (true, false), (false, true), (false, false)]
        );

        ask(&server, true).await.unwrap();
        assert_eq!(fields_sent(&server)[4..], [(false, false)]);
    }

    #[tokio::test]
    async fn a_lone_temperature_is_retried_without_it() {
        let server = rejecting(&["temperature"]).await;
        assert_eq!(ask(&server, false).await, Ok(Some("Cleaned text.".into())));
        assert_eq!(fields_sent(&server), [(false, true), (false, false)]);
    }

    #[tokio::test]
    async fn a_rejection_unrelated_to_the_fields_blames_neither() {
        // The request is refused whatever it carries (a bad prompt, say).
        let server = serve(|_| {
            (
                "400 Bad Request",
                r#"{"error":{"message":"Bad request"}}"#.to_string(),
            )
        })
        .await;
        let error = ask(&server, true).await.unwrap_err();
        assert!(error.contains("400"), "{error}");
        assert_eq!(fields_sent(&server).len(), 4);

        // Nothing was remembered, so the next request tries both again.
        let _ = ask(&server, true).await;
        assert_eq!(fields_sent(&server)[4], (true, true));
    }

    #[tokio::test]
    async fn a_server_error_is_not_retried() {
        let server = serve(|_| ("500 Internal Server Error", "{}".to_string())).await;
        assert!(ask(&server, true).await.is_err());
        assert_eq!(fields_sent(&server), [(true, true)]);
    }

    #[tokio::test]
    async fn the_cap_goes_out_only_while_thinking_is_off() {
        let server = serve(|_| ("200 OK", completion("Cleaned text."))).await;
        ask_capped(&server, true).await.unwrap();
        ask_capped(&server, false).await.unwrap();
        assert_eq!(
            caps_sent(&server),
            [(true, Some(serde_json::json!(300))), (false, None)]
        );
    }

    #[tokio::test]
    async fn rejected_reasoning_fields_take_the_cap_with_them() {
        // Left free to think, the model would spend the cap on thinking.
        let server = rejecting(&["reasoning_effort"]).await;
        assert_eq!(
            ask_capped(&server, true).await,
            Ok(Some("Cleaned text.".into()))
        );
        assert_eq!(
            caps_sent(&server),
            [(true, Some(serde_json::json!(300))), (false, None)]
        );

        // Remembered: the next request carries neither.
        ask_capped(&server, true).await.unwrap();
        assert_eq!(caps_sent(&server)[2..], [(false, None)]);
    }

    #[test]
    fn anthropic_format_uses_api_key_headers() {
        let headers = build_headers(
            &anthropic_format_provider("https://example.com/anthropic/v1"),
            "key",
        )
        .unwrap();
        assert_eq!(headers["x-api-key"], "key");
        assert_eq!(headers["anthropic-version"], "2023-06-01");
        assert!(headers.get(AUTHORIZATION).is_none());

        let headers =
            build_headers(&provider("custom", "http://localhost:11434/v1"), "key").unwrap();
        assert_eq!(headers[AUTHORIZATION], "Bearer key");
        assert!(headers.get("x-api-key").is_none());
    }

    #[test]
    fn anthropic_request_carries_required_max_tokens() {
        let request = AnthropicMessagesRequest {
            model: "claude-haiku".to_string(),
            max_tokens: ANTHROPIC_MAX_TOKENS,
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
            }],
        };
        let json = serde_json::to_value(&request).unwrap();
        assert_eq!(json["max_tokens"], ANTHROPIC_MAX_TOKENS);
        assert_eq!(json["messages"][0]["role"], "user");
        assert!(json.get("stream").is_none());
        assert!(json.get("reasoning_effort").is_none());
    }

    #[test]
    fn anthropic_response_keeps_only_text_blocks() {
        let response: AnthropicMessagesResponse = serde_json::from_str(
            r#"{"content":[{"type":"thinking","thinking":"hmm"},{"type":"text","text":"Hello"},{"type":"text","text":" world"}]}"#,
        )
        .unwrap();
        assert_eq!(response.into_text().as_deref(), Some("Hello world"));

        let empty: AnthropicMessagesResponse = serde_json::from_str(r#"{"content":[]}"#).unwrap();
        assert_eq!(empty.into_text(), None);
    }

    #[tokio::test]
    async fn anthropic_format_parses_messages_response() {
        let base_url = serve_one_response(
            "200 OK",
            r#"{"type":"message","role":"assistant","content":[{"type":"text","text":"Cleaned text"}]}"#,
        )
        .await;
        let result = send_chat_completion(
            &anthropic_format_provider(&base_url),
            "key".to_string(),
            "claude-haiku",
            "raw text".to_string(),
            true,
            None,
            None,
        )
        .await;
        assert_eq!(result, Ok(Some("Cleaned text".to_string())));
    }

    #[tokio::test]
    async fn chat_completion_rejects_truncated_response() {
        let base_url = serve_one_response(
            "200 OK",
            r#"{"choices":[{"message":{"content":"Cut off"},"finish_reason":"length"}]}"#,
        )
        .await;
        let result = send_chat_completion(
            &provider("custom", &base_url),
            "key".to_string(),
            "test-model",
            "raw text".to_string(),
            false,
            None,
            None,
        )
        .await;
        assert!(result.unwrap_err().contains("truncated"));
    }

    #[tokio::test]
    async fn anthropic_format_rejects_truncated_response() {
        let base_url = serve_one_response(
            "200 OK",
            r#"{"type":"message","stop_reason":"max_tokens","content":[{"type":"text","text":"Cut off"}]}"#,
        )
        .await;
        let result = send_chat_completion(
            &anthropic_format_provider(&base_url),
            "key".to_string(),
            "claude-haiku",
            "raw text".to_string(),
            true,
            None,
            None,
        )
        .await;
        assert!(result.unwrap_err().contains("truncated"));
    }
}
