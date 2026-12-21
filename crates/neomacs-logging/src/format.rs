//! 结构化 JSONL 格式化输出层（零额外外部依赖，直接基于 workspace 已有的 `serde_json`）。
//!
//! 开启 `NEOMACS_LOG_FORMAT=json` 时启用：每条事件输出标准单行 JSON，保留 `i64`/`u64`/`f64`/`bool`
//! 原生 JSON 类型，便于直接喂给 `jq`、Python 或 DuckDB 做延迟分位数与分组分析。

use std::fmt;
use std::io::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};
use tracing::Subscriber;
use tracing_subscriber::Layer;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::layer::Context;

/// 日志输出格式选择（由 `NEOMACS_LOG_FORMAT` 控制）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogFormat {
    /// 人类可读的紧凑文本格式（默认）。
    Compact,
    /// 机器友好的单行结构化 JSONL 格式。
    Json,
}

impl LogFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Json => "json",
        }
    }

    pub(crate) fn from_env() -> Self {
        match std::env::var("NEOMACS_LOG_FORMAT")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("json" | "jsonl") => Self::Json,
            _ => Self::Compact,
        }
    }
}

/// 采集 `tracing::Event` 所有字段为强类型 `serde_json::Value`。
#[derive(Default)]
pub(crate) struct JsonFieldVisitor {
    pub(crate) message: Option<String>,
    pub(crate) fields: Map<String, Value>,
}

impl tracing::field::Visit for JsonFieldVisitor {
    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.fields.insert(field.name().to_string(), Value::from(value));
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.fields.insert(field.name().to_string(), Value::from(value));
    }

    fn record_f64(&mut self, field: &tracing::field::Field, value: f64) {
        let v = serde_json::Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(value.to_string()));
        self.fields.insert(field.name().to_string(), v);
    }

    fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
        self.fields.insert(field.name().to_string(), Value::Bool(value));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            self.fields
                .insert(field.name().to_string(), Value::String(value.to_string()));
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
        let rendered = format!("{value:?}");
        if field.name() == "message" {
            self.message = Some(rendered);
        } else {
            self.fields
                .insert(field.name().to_string(), Value::String(rendered));
        }
    }
}

pub(crate) fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub(crate) fn current_thread_label() -> String {
    let cur = std::thread::current();
    match cur.name() {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => format!("{:?}", cur.id()),
    }
}

/// 将 `tracing` 事件以单行 JSONL 写入任意 `MakeWriter` 的轻量 Layer。
pub(crate) struct JsonEventLayer<W> {
    make_writer: W,
}

impl<W> JsonEventLayer<W> {
    pub(crate) fn new(make_writer: W) -> Self {
        Self { make_writer }
    }
}

impl<S, W> Layer<S> for JsonEventLayer<W>
where
    S: Subscriber,
    W: for<'a> MakeWriter<'a> + Send + Sync + 'static,
{
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        let mut visitor = JsonFieldVisitor::default();
        event.record(&mut visitor);

        let mut root = Map::with_capacity(6);
        root.insert("ts_ms".to_string(), Value::from(now_epoch_ms()));
        root.insert("level".to_string(), Value::String(meta.level().as_str().to_string()));
        root.insert("target".to_string(), Value::String(meta.target().to_string()));
        root.insert("thread".to_string(), Value::String(current_thread_label()));
        if let Some(msg) = visitor.message {
            root.insert("message".to_string(), Value::String(msg));
        }
        if !visitor.fields.is_empty() {
            root.insert("fields".to_string(), Value::Object(visitor.fields));
        }

        if let Ok(mut encoded) = serde_json::to_vec(&Value::Object(root)) {
            encoded.push(b'\n');
            let mut writer = self.make_writer.make_writer();
            let _ = writer.write_all(&encoded);
        }
    }
}
