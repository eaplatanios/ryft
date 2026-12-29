//! [`JsonValue`] retains key order and number types when a chat template renders tool declarations and calls. Parse
//! the original text with [`JsonValue::parse`] and choose the template's [`JsonFormat`] when writing it back. Both
//! operations report invalid values with [`JsonError`].

use std::collections::{HashMap, HashSet};
use std::fmt::{Display, Write};
use std::mem::take;
use std::ops::Range;

use serde_json::{Value, to_string};
use thiserror::Error;

use crate::renderers::responses::ValueDelta;

/// Maximum nesting depth of arrays and objects that [`JsonValue::parse`] accepts.
pub(super) const MAXIMUM_DEPTH: usize = 128;

/// Number of keys to search directly before indexing a larger object.
const LINEAR_SEARCH_LIMIT: usize = 16;

/// Error returned when JSON text cannot be parsed or when a [`JsonValue`] cannot be serialized. A parsing error
/// contains the position of the problem but none of the text, which can be private.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum JsonError {
    #[error("invalid JSON: {message}")]
    Invalid { message: String },
}

impl JsonError {
    /// Describes a syntax error at a byte position without including any source text.
    fn at(position: usize, description: impl Display) -> Self {
        Self::Invalid { message: format!("{description} at byte {position}") }
    }
}

/// Separators and key order that [`JsonValue::to_json`] applies to every object and array, including nested ones.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum JsonFormat {
    /// Keep keys in insertion order and use the default separators of Python's `json.dumps` (i.e., `, ` and `: `).
    Spaced,

    /// Keep keys in insertion order and use `,` and `:` without spaces.
    Compact,

    /// Sort keys by Unicode code point and use `, ` and `: `.
    SortedSpaced,

    /// Sort keys by Unicode code point and use `,` and `:` without spaces.
    SortedCompact,
}

impl JsonFormat {
    /// Returns the separator between items and the separator between a key and its value.
    fn separators(self) -> (&'static str, &'static str) {
        match self {
            Self::Spaced | Self::SortedSpaced => (", ", ": "),
            Self::Compact | Self::SortedCompact => (",", ":"),
        }
    }
}

/// JSON value whose objects preserve the order of their keys.
///
/// Chat templates use Python's `json.dumps`, whose output depends on the insertion order of object keys and on whether
/// a number was parsed as an integer or as a float. [`JsonValue::parse`] follows Python's `json.loads` in both
/// respects. [`JsonValue::to_json`] spells values like `json.dumps(value, ensure_ascii=False)` with the selected
/// separators and key order.
///
/// Conversion from [`serde_json::Value`] preserves the map's iteration order and rejects unsigned integers outside the
/// range of [`i64`]. The map may already have reordered the keys, and the parser may have converted integers such as
/// `-0` or values larger than [`u64::MAX`] to floats. Parse the original text to retain key order and number types.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    /// The `null` literal.
    Null,

    /// The `true` or `false` literal.
    Boolean(bool),

    /// Number without a fraction or an exponent (e.g., `-2`).
    Integer(i64),

    /// Number with a fraction or an exponent (e.g., `1.0` or `1e-07`).
    Float(f64),

    /// String.
    String(String),

    /// Array of values.
    Array(Vec<JsonValue>),

    /// Object, as its key and value pairs in insertion order. Each key must occur at most once.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Parses `json`, which must contain exactly one JSON value surrounded by optional whitespace. As in Python's
    /// `json.loads`, the first occurrence of a key determines its position and the last occurrence determines its
    /// value.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Invalid`] for malformed JSON, `NaN`, `Infinity`, floats that overflow to infinity, integers
    /// that do not fit in an [`i64`], unpaired surrogate escapes, unescaped control characters in strings, or nesting
    /// deeper than 128 levels.
    #[inline]
    pub fn parse(json: &str) -> Result<Self, JsonError> {
        JsonParser::parse(json, MAXIMUM_DEPTH, false)
    }

    /// Returns the value of `key` if this is an object containing that key, and [`None`] otherwise.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Null | Self::Boolean(_) | Self::Integer(_) | Self::Float(_) | Self::String(_) | Self::Array(_) => {
                None
            }
            Self::Object(entries) => entries.iter().find(|(entry_key, _)| entry_key == key).map(|(_, value)| value),
        }
    }

    /// Serializes this value on a single line, spelled like Python's `json.dumps` with `ensure_ascii=False`. Strings
    /// escape `"`, `\`, and the control characters below `U+0020`, and leave all other characters unescaped. Floats
    /// use the shortest digits that round trip, with a trailing `.0` for integral values and scientific notation (e.g.,
    /// `1e-07` and `1e+16`) when their decimal exponent is below -4 or at least 16. The [`JsonFormat`] determines the
    /// separators and key order.
    ///
    /// # Errors
    ///
    /// Returns [`JsonError::Invalid`] for a non-finite float or an object constructed with duplicate keys.
    pub fn to_json(&self, format: JsonFormat) -> Result<String, JsonError> {
        let mut json = String::new();
        self.write_json(format, &mut json)?;
        Ok(json)
    }

    /// Allows one additional enclosing object so a tool call can wrap arguments at the nesting limit.
    pub(super) fn parse_envelope(json: &str) -> Result<Self, JsonError> {
        JsonParser::parse(json, MAXIMUM_DEPTH + 1, false)
    }

    /// Parses verbatim arguments like [`Self::parse`], rejecting repeated keys so that every object in the original
    /// text has exactly the entries of its parsed representation.
    pub(super) fn parse_unique(json: &str) -> Result<Self, JsonError> {
        JsonParser::parse(json, MAXIMUM_DEPTH, true)
    }

    /// Returns whether a Jinja template treats this value as true when selecting a default parameter schema.
    pub(super) fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Boolean(value) => *value,
            Self::Integer(value) => *value != 0,
            Self::Float(value) => *value != 0.0,
            Self::String(value) => !value.is_empty(),
            Self::Array(values) => !values.is_empty(),
            Self::Object(entries) => !entries.is_empty(),
        }
    }

    /// Returns a key repeated in this value or one of its nested objects, if any.
    pub(super) fn duplicate_key(&self) -> Option<&str> {
        match self {
            Self::Null | Self::Boolean(_) | Self::Integer(_) | Self::Float(_) | Self::String(_) => None,
            Self::Array(values) => values.iter().find_map(Self::duplicate_key),
            Self::Object(entries) => {
                duplicate_object_key(entries).or_else(|| entries.iter().find_map(|(_, value)| value.duplicate_key()))
            }
        }
    }

    /// Checks that a value built by hand can be written and parsed again without losing object entries. A renderer may
    /// recover a declaration by parsing the prompt, including its nested return schema.
    pub(super) fn validate(&self, depth: usize) -> Result<(), JsonError> {
        match self {
            Self::Array(_) | Self::Object(_) if depth == MAXIMUM_DEPTH => {
                return Err(JsonError::Invalid { message: format!("nesting exceeds {MAXIMUM_DEPTH} levels") });
            }
            Self::Array(values) => {
                for value in values {
                    value.validate(depth + 1)?;
                }
            }
            Self::Object(entries) => {
                if let Some(key) = duplicate_object_key(entries) {
                    return Err(JsonError::Invalid { message: format!("duplicate key `{key}`") });
                }
                for (_, value) in entries {
                    value.validate(depth + 1)?;
                }
            }
            Self::Float(value) if !value.is_finite() => {
                return Err(JsonError::Invalid { message: "non-finite number".to_string() });
            }
            Self::Null | Self::Boolean(_) | Self::Integer(_) | Self::Float(_) | Self::String(_) => {}
        }
        Ok(())
    }

    /// Appends the serialization of [`JsonValue::to_json`] to `json`.
    pub(super) fn write_json(&self, format: JsonFormat, json: &mut String) -> Result<(), JsonError> {
        match self {
            Self::Null => json.push_str("null"),
            Self::Boolean(value) => json.push_str(if *value { "true" } else { "false" }),
            Self::Integer(value) => write!(json, "{value}").unwrap(),
            Self::Float(value) => json.push_str(&format_float(*value)?),
            Self::String(value) => write_string(value, json),
            Self::Array(values) => {
                let (separator, _) = format.separators();
                json.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        json.push_str(separator);
                    }
                    value.write_json(format, json)?;
                }
                json.push(']');
            }
            Self::Object(entries) => {
                if let Some(key) = duplicate_object_key(entries) {
                    return Err(JsonError::Invalid { message: format!("duplicate object key `{key}`") });
                }

                match format {
                    JsonFormat::Spaced | JsonFormat::Compact => Self::write_object(entries, format, json)?,
                    JsonFormat::SortedSpaced | JsonFormat::SortedCompact => {
                        let mut entries = entries.iter().collect::<Vec<_>>();
                        entries.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
                        Self::write_object(entries, format, json)?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Writes entries with unique keys in the supplied order. Nested objects follow the key order of `format`.
    pub(super) fn write_object<'o>(
        entries: impl IntoIterator<Item = &'o (String, Self)>,
        format: JsonFormat,
        json: &mut String,
    ) -> Result<(), JsonError> {
        let (item_separator, key_separator) = format.separators();
        json.push('{');
        for (index, (key, value)) in entries.into_iter().enumerate() {
            if index > 0 {
                json.push_str(item_separator);
            }

            write_string(key, json);
            json.push_str(key_separator);
            value.write_json(format, json)?;
        }

        json.push('}');

        Ok(())
    }
}

impl TryFrom<Value> for JsonValue {
    type Error = JsonError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        Ok(match value {
            Value::Null => Self::Null,
            Value::Bool(value) => Self::Boolean(value),
            Value::Number(number) if number.is_f64() => Self::Float(number.as_f64().unwrap()),
            Value::Number(number) => Self::Integer(number.as_i64().ok_or_else(|| JsonError::Invalid {
                message: format!("number `{number}` does not fit in an `i64`"),
            })?),
            Value::String(value) => Self::String(value),
            Value::Array(values) => Self::Array(values.into_iter().map(Self::try_from).collect::<Result<_, _>>()?),
            Value::Object(entries) => Self::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| Self::try_from(value).map(|value| (key, value)))
                    .collect::<Result<_, _>>()?,
            ),
        })
    }
}

/// A JSON object under construction. Whole JSON documents and streamed argument values follow the same rule for
/// repeated keys, keeping the first position and the last value.
#[derive(Clone, Debug, Default)]
pub(super) struct JsonObject {
    /// Entries in insertion order.
    entries: Vec<(String, JsonValue)>,

    /// Positions of the keys once the object exceeds [`LINEAR_SEARCH_LIMIT`] entries.
    indices: HashMap<String, usize>,
}

impl JsonObject {
    /// Inserts `value` under `key` and returns whether the key was new.
    pub(super) fn insert(&mut self, key: String, value: JsonValue) -> bool {
        // Most tool calls have few arguments. Only larger objects need an index to bound the cost of finding repeated
        // keys. Compare the decoded keys so different escapes of the same key also match.
        let index = if self.entries.len() < LINEAR_SEARCH_LIMIT {
            self.entries.iter().position(|(name, _)| name == &key)
        } else {
            if self.indices.is_empty() {
                self.indices.extend(self.entries.iter().enumerate().map(|(index, (key, _))| (key.clone(), index)));
            }
            self.indices.get(&key).copied()
        };

        if let Some(index) = index {
            self.entries[index].1 = value;
            false
        } else {
            if !self.indices.is_empty() {
                self.indices.insert(key.clone(), self.entries.len());
            }

            self.entries.push((key, value));
            true
        }
    }

    /// Returns the completed object, releasing its key index.
    pub(super) fn into_value(self) -> JsonValue {
        JsonValue::Object(self.entries)
    }
}

/// Reads a single JSON document across fragments and reports each [`ValueDelta`] with the bytes that produced it.
/// Only the current key, number or incomplete escape needs storage in addition to the open containers. A consumer
/// collecting objects applies the rule for repeated keys as it receives their values.
#[derive(Clone, Debug)]
pub(super) struct JsonReader {
    /// Next token or partial token.
    state: JsonState,

    /// Closing delimiter of each open container, outermost first.
    delimiters: Vec<u8>,

    /// Number of containers allowed, including the envelope when present.
    maximum_depth: usize,

    /// Absolute byte offset of the next input.
    position: usize,

    /// First byte of the current key, number or literal.
    start: usize,

    /// Decoded key or original number spelling, released when emitted.
    pending: String,

    /// Prefix of an escape split across chunks, at most eleven bytes of a surrogate pair.
    escape: String,
}

impl JsonReader {
    /// Starts a JSON document. An envelope around the arguments allows one extra level of nesting.
    pub(super) fn new(envelope: bool) -> Self {
        Self {
            state: JsonState::Value,
            delimiters: Vec::new(),
            maximum_depth: MAXIMUM_DEPTH + usize::from(envelope),
            position: 0,
            start: 0,
            pending: String::new(),
            escape: String::new(),
        }
    }

    /// Returns whether the next bytes belong to a string, including a quoted object key.
    pub(super) fn in_string(&self) -> bool {
        matches!(self.state, JsonState::String { .. })
    }

    /// Consumes the next fragment. Keys include their quotes. Each escape contributes all its bytes to one character.
    /// Stop feeding the reader on the first error, even when the format reports that error only at the end of a call.
    pub(super) fn push(&mut self, text: &str, mut emit: impl FnMut(ValueDelta, Range<usize>)) -> Result<(), JsonError> {
        let offset = self.position;
        while self.position - offset < text.len() {
            let remaining = &text[self.position - offset..];
            let byte = remaining.as_bytes()[0];
            match self.state {
                JsonState::String { key } => self.read_string(remaining, key, &mut emit)?,
                JsonState::Number => {
                    let length = remaining
                        .bytes()
                        .take_while(|byte| matches!(byte, b'0'..=b'9' | b'+' | b'-' | b'e' | b'E' | b'.'))
                        .count();
                    self.pending.push_str(&remaining[..length]);
                    self.position += length;
                    if length < remaining.len() {
                        self.end_number(Some(remaining.as_bytes()[length]), &mut emit)?;
                    }
                }
                JsonState::Literal(literal) => {
                    let suffix = &literal[self.position - self.start..];
                    let length = suffix.len().min(remaining.len());
                    if remaining.as_bytes()[..length] != suffix.as_bytes()[..length] {
                        return Err(JsonError::at(self.start, format!("expected `{literal}`")));
                    }
                    self.position += length;
                    if length == suffix.len() {
                        let value = match literal {
                            "null" => ValueDelta::Null,
                            "true" => ValueDelta::Boolean(true),
                            "false" => ValueDelta::Boolean(false),
                            _ => unreachable!(),
                        };
                        emit(value, self.start..self.position);
                        self.state = JsonState::Delimiter;
                    }
                }
                _ if is_whitespace(byte) => self.position += 1,
                JsonState::FirstKey | JsonState::FirstValue | JsonState::Delimiter
                    if self.delimiters.last() == Some(&byte) =>
                {
                    self.delimiters.pop();
                    let delta = if byte == b']' { ValueDelta::ArrayEnd } else { ValueDelta::ObjectEnd };
                    emit(delta, self.position..self.position + 1);
                    self.position += 1;
                    self.state = JsonState::Delimiter;
                }
                JsonState::FirstValue | JsonState::Value => {
                    self.start = self.position;
                    self.state = match byte {
                        b'n' => JsonState::Literal("null"),
                        b't' => JsonState::Literal("true"),
                        b'f' => JsonState::Literal("false"),
                        b'-' | b'0'..=b'9' => JsonState::Number,
                        b'"' => {
                            emit(ValueDelta::StringStart, self.position..self.position + 1);
                            self.position += 1;
                            JsonState::String { key: false }
                        }
                        b'[' | b'{' => {
                            if self.delimiters.len() == self.maximum_depth {
                                return Err(JsonError::at(
                                    self.position,
                                    format!("nesting exceeds {} levels", self.maximum_depth),
                                ));
                            }
                            let (end, delta, next) = if byte == b'[' {
                                (b']', ValueDelta::ArrayStart, JsonState::FirstValue)
                            } else {
                                (b'}', ValueDelta::ObjectStart, JsonState::FirstKey)
                            };
                            self.delimiters.push(end);
                            emit(delta, self.position..self.position + 1);
                            self.position += 1;
                            next
                        }
                        _ => return Err(JsonError::at(self.position, "unexpected character")),
                    };
                }
                JsonState::FirstKey | JsonState::Key if byte == b'"' => {
                    self.start = self.position;
                    self.position += 1;
                    self.state = JsonState::String { key: true };
                }
                JsonState::Colon if byte == b':' => {
                    self.position += 1;
                    self.state = JsonState::Value;
                }
                JsonState::Delimiter if byte == b',' && !self.delimiters.is_empty() => {
                    self.position += 1;
                    self.state = if self.delimiters.last() == Some(&b'}') { JsonState::Key } else { JsonState::Value };
                }
                JsonState::FirstKey | JsonState::Key | JsonState::Colon | JsonState::Delimiter => {
                    return Err(JsonError::at(self.position, "unexpected character"));
                }
            }
        }
        Ok(())
    }

    /// Accounts for literal string content between two quotes supplied through [`Self::push`]. Returns whether to
    /// emit the content immediately. Keys are held until the closing quote. Count the bytes [`write_string`] would add
    /// so later errors retain their positions in the equivalent JSON document without allocating an escaped copy.
    pub(super) fn advance_string(&mut self, text: &str) -> bool {
        let JsonState::String { key } = self.state else { unreachable!() };
        if key {
            self.pending.push_str(text);
        }

        self.position += text.len();
        for byte in text.bytes() {
            self.position += match byte {
                b'"' | b'\\' | b'\n' | b'\r' | b'\t' | 8 | 12 => 1,
                0..=31 => 5,
                _ => 0,
            };
        }

        !key
    }

    /// Commits a trailing number and checks that the document contains exactly one complete value.
    pub(super) fn finish(&mut self, mut emit: impl FnMut(ValueDelta, Range<usize>)) -> Result<(), JsonError> {
        match self.state {
            JsonState::String { .. } => {
                if !self.escape.is_empty() {
                    JsonParser::fragment(&self.escape, self.position - self.escape.len()).parse_escape(true)?;
                }
                return Err(JsonError::at(self.position, "unterminated string"));
            }
            JsonState::Literal(literal) => return Err(JsonError::at(self.start, format!("expected `{literal}`"))),
            JsonState::Number => self.end_number(None, &mut emit)?,
            JsonState::FirstKey
            | JsonState::Key
            | JsonState::Colon
            | JsonState::FirstValue
            | JsonState::Value
            | JsonState::Delimiter => {}
        }

        if self.delimiters.is_empty() && self.state == JsonState::Delimiter {
            Ok(())
        } else {
            Err(JsonError::at(self.position, "unexpected end of input"))
        }
    }

    /// Validates a number only after finding its end. A fragment such as `1` could still become `1e-2`.
    fn end_number(
        &mut self,
        next: Option<u8>,
        emit: &mut impl FnMut(ValueDelta, Range<usize>),
    ) -> Result<(), JsonError> {
        let mut parser = JsonParser::fragment(&self.pending, self.start);

        parser.parse_number()?;
        if parser.peek().is_some() {
            return Err(parser.unexpected_character());
        }

        if next.is_none() && !self.delimiters.is_empty() {
            return Err(parser.unexpected_character());
        }

        if let Some(byte) = next
            && !is_whitespace(byte)
            && self.delimiters.last() != Some(&byte)
            && (byte != b',' || self.delimiters.is_empty())
        {
            return Err(parser.error("unexpected character"));
        }

        emit(ValueDelta::Number(take(&mut self.pending)), self.start..self.position);
        self.state = JsonState::Delimiter;

        Ok(())
    }

    /// Emits a maximal run of ordinary characters, one complete escape or the closing quote. Keys become one delta
    /// regardless of how the input was split.
    fn read_string(
        &mut self,
        text: &str,
        key: bool,
        emit: &mut impl FnMut(ValueDelta, Range<usize>),
    ) -> Result<(), JsonError> {
        if !self.escape.is_empty() || text.starts_with('\\') {
            let start = self.position - self.escape.len();
            let input = if self.escape.is_empty() {
                text
            } else {
                // Only copy enough of the next fragment to finish the longest possible escape, a surrogate pair.
                let limit = text.ceil_char_boundary((12 - self.escape.len()).min(text.len()));
                self.escape.push_str(&text[..limit]);
                &self.escape
            };

            let mut parser = JsonParser::fragment(input, start);
            let Some(character) = parser.parse_escape(false)? else {
                if self.escape.is_empty() {
                    self.escape.push_str(text);
                }
                self.position += text.len();
                return Ok(());
            };

            self.position = start + parser.position;
            self.escape.clear();

            if key {
                self.pending.push(character);
            } else {
                emit(ValueDelta::StringContent(character.to_string()), start..self.position);
            }
        } else if text.starts_with('"') {
            self.position += 1;
            if key {
                emit(ValueDelta::Key(take(&mut self.pending)), self.start..self.position);
                self.state = JsonState::Colon;
            } else {
                emit(ValueDelta::StringEnd, self.position - 1..self.position);
                self.state = JsonState::Delimiter;
            }
        } else {
            let length = string_content_length(text);
            if length == 0 {
                return Err(JsonError::at(self.position, "unescaped control character in string"));
            }

            let content = &text[..length];
            if key {
                self.pending.push_str(content);
            } else {
                emit(ValueDelta::StringContent(content.to_string()), self.position..self.position + length);
            }

            self.position += length;
        }

        Ok(())
    }
}

/// Grammar position within the current container. Only the first key or value can be replaced by an immediate close.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum JsonState {
    /// Expects the first key after `{` or a closing `}` for an empty object.
    FirstKey,

    /// Requires a quoted key after a comma in an object.
    Key,

    /// Expects the colon between an object key and its value.
    Colon,

    /// Expects the first element after `[` or a closing `]` for an empty array.
    FirstValue,

    /// Requires a value at the start of the document, after an object key's colon or after a comma in an array.
    Value,

    /// Expects a comma or the matching closing delimiter after a value. At the top level only whitespace may follow.
    Delimiter,

    /// Reads a quoted string. When `key` is true, the reader collects the entire key before emitting it. Otherwise,
    /// it emits the decoded content incrementally.
    String { key: bool },

    /// Collects the spelling of a number until the next character or the end of input establishes its boundary.
    Number,

    /// Matches the input against the complete spelling of `null`, `true` or `false` across fragments.
    Literal(&'static str),
}

/// Recursive descent parser state of [`JsonValue::parse`].
struct JsonParser<'o> {
    /// Text being parsed.
    json: &'o str,

    /// Start of this fragment within the document, used to report absolute error positions.
    offset: usize,

    /// Byte offset of the next unparsed character of [`Self::json`].
    position: usize,

    /// Maximum number of enclosing objects and arrays, including any envelope supplied by the format.
    maximum_depth: usize,

    /// Whether to reject repeated keys in every object.
    require_unique_keys: bool,
}

impl<'o> JsonParser<'o> {
    /// Reads an individual lexeme from a stream, retaining its original offset in diagnostics.
    fn fragment(json: &'o str, offset: usize) -> Self {
        Self { json, offset, position: 0, maximum_depth: MAXIMUM_DEPTH, require_unique_keys: false }
    }

    /// Parses one JSON value and checks that the input contains no other values.
    fn parse(json: &'o str, maximum_depth: usize, require_unique_keys: bool) -> Result<JsonValue, JsonError> {
        let mut parser = Self { json, offset: 0, position: 0, maximum_depth, require_unique_keys };
        parser.skip_whitespace();
        let value = parser.parse_value(0)?;
        parser.skip_whitespace();
        if parser.position < json.len() {
            return Err(parser.unexpected_character());
        }
        Ok(value)
    }

    /// Parses the value at the current position, which is nested in `depth` arrays and objects.
    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        match self.peek() {
            Some(b'n') => self.parse_literal("null", JsonValue::Null),
            Some(b't') => self.parse_literal("true", JsonValue::Boolean(true)),
            Some(b'f') => self.parse_literal("false", JsonValue::Boolean(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(b'[' | b'{') if depth == self.maximum_depth => {
                Err(self.error(format!("nesting exceeds {} levels", self.maximum_depth)))
            }
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            _ => Err(self.unexpected_character()),
        }
    }

    /// Parses an array whose elements are nested at `depth`.
    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.position += 1;
        self.skip_whitespace();

        let mut values = Vec::new();
        if self.peek() == Some(b']') {
            self.position += 1;
            return Ok(JsonValue::Array(values));
        }

        loop {
            values.push(self.parse_value(depth)?);
            if self.parse_delimiter(b']')? {
                return Ok(JsonValue::Array(values));
            }
        }
    }

    /// Parses an object whose values are nested at `depth`.
    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        self.position += 1;
        self.skip_whitespace();
        let mut object = JsonObject::default();
        if self.peek() == Some(b'}') {
            self.position += 1;
            return Ok(object.into_value());
        }

        loop {
            if self.peek() != Some(b'"') {
                return Err(self.unexpected_character());
            }

            let key_start = self.position;
            let key = self.parse_string()?;
            self.skip_whitespace();
            if self.peek() != Some(b':') {
                return Err(self.unexpected_character());
            }

            self.position += 1;
            self.skip_whitespace();
            let value = self.parse_value(depth)?;

            if !object.insert(key, value) && self.require_unique_keys {
                return Err(JsonError::Invalid { message: format!("duplicate object key at byte {key_start}") });
            }

            if self.parse_delimiter(b'}')? {
                return Ok(object.into_value());
            }
        }
    }

    /// Consumes the delimiter after an array element or object entry. Returns `true` at the end of the container and
    /// `false` after a comma, leaving the parser at the next item.
    fn parse_delimiter(&mut self, end: u8) -> Result<bool, JsonError> {
        self.skip_whitespace();
        match self.peek() {
            Some(b',') => {
                self.position += 1;
                self.skip_whitespace();
                Ok(false)
            }
            Some(byte) if byte == end => {
                self.position += 1;
                Ok(true)
            }
            _ => Err(self.unexpected_character()),
        }
    }

    /// Parses the literal `literal` at the current position, which then represents `value`.
    fn parse_literal(&mut self, literal: &str, value: JsonValue) -> Result<JsonValue, JsonError> {
        if self.json[self.position..].starts_with(literal) {
            self.position += literal.len();
            Ok(value)
        } else {
            Err(self.error(format!("expected `{literal}`")))
        }
    }

    /// Parses the number at the current position. Numbers with a fraction or an exponent are floats and all other
    /// numbers are integers.
    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.position;
        if self.peek() == Some(b'-') {
            self.position += 1;
        }

        match self.peek() {
            Some(b'0') => self.position += 1,
            Some(b'1'..=b'9') => self.skip_digits(),
            _ => return Err(self.error("expected a digit")),
        }

        let mut float = false;
        if self.peek() == Some(b'.') {
            float = true;
            self.position += 1;

            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error("expected a digit"));
            }

            self.skip_digits();
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            float = true;
            self.position += 1;

            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.position += 1;
            }

            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error("expected a digit"));
            }

            self.skip_digits();
        }

        let invalid_number = |description: &str| JsonError::Invalid {
            message: format!("the number at byte {} {description}", self.offset + start),
        };

        let number = &self.json[start..self.position];
        if float {
            // Rust parses decimal numbers with correct rounding, so the result matches Python's `float`.
            let value = number.parse::<f64>().unwrap();
            if !value.is_finite() {
                return Err(invalid_number("is not finite"));
            }
            Ok(JsonValue::Float(value))
        } else {
            number
                .parse::<i64>()
                .map(JsonValue::Integer)
                .map_err(|_| invalid_number("does not fit in an `i64`"))
        }
    }

    /// Parses the string at the current position, which starts with `"`.
    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.position += 1;
        let mut value = String::new();
        loop {
            let remaining = &self.json[self.position..];
            let offset = string_content_length(remaining);
            if offset == remaining.len() {
                self.position = self.json.len();
                return Err(self.error("unterminated string"));
            }
            value.push_str(&remaining[..offset]);
            self.position += offset;
            match self.json.as_bytes()[self.position] {
                b'"' => {
                    self.position += 1;
                    return Ok(value);
                }
                b'\\' => value.push(self.parse_escape(true)?.unwrap()),
                _ => return Err(self.error("unescaped control character in string")),
            }
        }
    }

    /// Reads one escape, including a surrogate pair if necessary. An incomplete escape in a non-final fragment
    /// returns [`None`] so the reader can supply the missing bytes.
    fn parse_escape(&mut self, is_last: bool) -> Result<Option<char>, JsonError> {
        self.position += 1;
        let escaped = match self.peek() {
            Some(b'"') => '"',
            Some(b'\\') => '\\',
            Some(b'/') => '/',
            Some(b'b') => '\u{8}',
            Some(b'f') => '\u{c}',
            Some(b'n') => '\n',
            Some(b'r') => '\r',
            Some(b't') => '\t',
            Some(b'u') => {
                self.position += 1;
                return self.parse_unicode_escape(is_last);
            }
            None if !is_last => return Ok(None),
            _ => return Err(self.error("invalid escape sequence")),
        };
        self.position += 1;
        Ok(Some(escaped))
    }

    /// Parses a Unicode escape after its `\u` prefix, consuming a second escape for a surrogate pair.
    fn parse_unicode_escape(&mut self, is_last: bool) -> Result<Option<char>, JsonError> {
        if !is_last && self.json.len() < self.position + 4 {
            return Ok(None);
        }
        let high = self.parse_hexadecimal_code_unit()?;
        let remaining = &self.json[self.position..];
        let code_point = match high {
            0xd800..=0xdbff if remaining.starts_with("\\u") => {
                if !is_last && remaining.len() < 6 {
                    return Ok(None);
                }
                self.position += 2;
                let low = self.parse_hexadecimal_code_unit()?;
                if !(0xdc00..=0xdfff).contains(&low) {
                    return Err(self.error("unpaired surrogate escape"));
                }
                0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00)
            }
            0xd800..=0xdbff if !is_last && "\\u".starts_with(remaining) => return Ok(None),
            0xd800..=0xdfff => return Err(self.error("unpaired surrogate escape")),
            _ => high,
        };
        Ok(char::from_u32(code_point))
    }

    /// Parses the four hexadecimal digits of a `\u` escape at the current position.
    fn parse_hexadecimal_code_unit(&mut self) -> Result<u32, JsonError> {
        let digits = self.json.get(self.position..self.position + 4).unwrap_or_default();
        if digits.len() != 4 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(self.error("invalid unicode escape"));
        }
        self.position += 4;
        Ok(u32::from_str_radix(digits, 16).unwrap())
    }

    /// Advances past the ASCII digits at the current position.
    fn skip_digits(&mut self) {
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.position += 1;
        }
    }

    /// Advances past the JSON whitespace (i.e., spaces, tabs, line feeds, and carriage returns) at the current
    /// position.
    fn skip_whitespace(&mut self) {
        while self.peek().is_some_and(is_whitespace) {
            self.position += 1;
        }
    }

    /// Returns the byte at the current position, or [`None`] at the end of the input.
    fn peek(&self) -> Option<u8> {
        self.json.as_bytes().get(self.position).copied()
    }

    /// Returns the error for the unexpected character, or the unexpected end of the input, at the current position.
    fn unexpected_character(&self) -> JsonError {
        match self.peek() {
            Some(_) => self.error("unexpected character"),
            None => self.error("unexpected end of input"),
        }
    }

    /// Returns a [`JsonError::Invalid`] error with `description` at the current position.
    fn error(&self, description: impl Display) -> JsonError {
        JsonError::at(self.offset + self.position, description)
    }
}

/// Returns the number of ordinary UTF-8 bytes before an escape, quote or control character in a JSON string.
fn string_content_length(text: &str) -> usize {
    text.bytes().position(|byte| matches!(byte, b'"' | b'\\' | 0..=0x1f)).unwrap_or(text.len())
}

/// Returns whether `byte` is one of the four whitespace characters allowed by JSON.
fn is_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

/// Returns the first key encountered twice in a single object.
fn duplicate_object_key(entries: &[(String, JsonValue)]) -> Option<&str> {
    if entries.len() <= LINEAR_SEARCH_LIMIT {
        for (index, (key, _)) in entries.iter().enumerate() {
            if entries[..index].iter().any(|(other, _)| other == key) {
                return Some(key);
            }
        }
        return None;
    }

    let mut keys = HashSet::with_capacity(entries.len());
    entries.iter().find(|(key, _)| !keys.insert(key)).map(|(key, _)| key.as_str())
}

/// Appends `value` to `json` as a JSON string, spelled like Python's `json.dumps` with `ensure_ascii=False`.
pub(super) fn write_string(value: &str, json: &mut String) {
    // Most keys can be copied directly. The JSON serializer escapes the same characters as Python and uses lowercase
    // hexadecimal digits.
    if value.bytes().any(|byte| matches!(byte, b'"' | b'\\' | 0..=0x1f)) {
        json.push_str(&to_string(value).unwrap());
    } else {
        json.push('"');
        json.push_str(value);
        json.push('"');
    }
}

/// Formats `value` like Python's `repr` of a float, which is also how `json.dumps` spells floats. The digits are the
/// shortest that round trip, the notation is positional when the decimal exponent is in `-4..16` (with a trailing `.0`
/// for integral values), and the notation is scientific otherwise, with a signed exponent of at least two digits.
fn format_float(value: f64) -> Result<String, JsonError> {
    if !value.is_finite() {
        return Err(JsonError::Invalid { message: format!("cannot serialize the non-finite float `{value}`") });
    }

    // The JSON formatter resolves shortest-decimal ties to even, as Python does. Python switches to scientific notation
    // one decade earlier for small values and always writes a sign and at least two exponent digits.
    let digits = to_string(&value).unwrap();
    if let Some((mantissa, exponent)) = digits.split_once('e') {
        let exponent = exponent.parse::<i32>().unwrap();
        return Ok(format!("{mantissa}e{exponent:+03}"));
    }

    if let Some(fraction) = digits.trim_start_matches('-').strip_prefix("0.0000") {
        let sign = if value.is_sign_negative() { "-" } else { "" };
        let (first, rest) = fraction.split_at(1);
        let point = if rest.is_empty() { "" } else { "." };
        return Ok(format!("{sign}{first}{point}{rest}e-05"));
    }

    Ok(digits)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;

    fn read_json(json: &str, envelope: bool) -> Result<(), JsonError> {
        let mut reader = JsonReader::new(envelope);
        for (position, character) in json.char_indices() {
            reader.push(&json[position..position + character.len_utf8()], |_, _| {})?;
        }
        reader.finish(|_, _| {})
    }

    #[test]
    fn test_json_value_parse() {
        assert_eq!(
            JsonValue::parse(r#" {"b": [1, 2.0, -3e2, true, false, null], "a": "x\u00e9\ud83d\ude00\n\/"} "#),
            Ok(JsonValue::Object(vec![
                (
                    "b".to_string(),
                    JsonValue::Array(vec![
                        JsonValue::Integer(1),
                        JsonValue::Float(2.0),
                        JsonValue::Float(-300.0),
                        JsonValue::Boolean(true),
                        JsonValue::Boolean(false),
                        JsonValue::Null,
                    ]),
                ),
                ("a".to_string(), JsonValue::String("xé😀\n/".to_string())),
            ])),
        );
        assert_eq!(JsonValue::parse(r#""\b\f\r\t\"\\""#), Ok(JsonValue::String("\u{8}\u{c}\r\t\"\\".to_string())));

        assert_eq!(JsonValue::parse("[]"), Ok(JsonValue::Array(Vec::new())));
        assert_eq!(JsonValue::parse("{}"), Ok(JsonValue::Object(Vec::new())));
        assert_eq!(JsonValue::parse("-0"), Ok(JsonValue::Integer(0)));
    }

    #[test]
    fn test_json_value_parse_repeated_keys() {
        // Like Python's `json.loads`, the first occurrence determines the position and the last one the value.
        assert_eq!(
            JsonValue::parse(r#"{"b": 1, "a": 2, "\u0062": 3}"#),
            Ok(JsonValue::Object(vec![
                ("b".to_string(), JsonValue::Integer(3)),
                ("a".to_string(), JsonValue::Integer(2)),
            ])),
        );

        // Larger objects use an index that must cover both earlier keys and keys added after the index was built.
        let entries = (0..20).map(|key| format!(r#""{key}":0"#)).collect::<Vec<_>>().join(",");
        let json = format!(r#"{{{entries},"0":1,"19":2}}"#);
        let mut expected = (0..20).map(|key| (key.to_string(), JsonValue::Integer(0))).collect::<Vec<_>>();
        expected[0].1 = JsonValue::Integer(1);
        expected[19].1 = JsonValue::Integer(2);
        assert_eq!(JsonValue::parse(&json), Ok(JsonValue::Object(expected)));
    }

    #[test]
    fn test_json_value_parse_errors() {
        // Literals, separators and trailing input.
        assert!(matches!(
            JsonValue::parse(""),
            Err(JsonError::Invalid { message }) if message == "unexpected end of input at byte 0",
        ));
        assert!(matches!(
            JsonValue::parse("nul"),
            Err(JsonError::Invalid { message }) if message == "expected `null` at byte 0",
        ));
        assert!(matches!(
            JsonValue::parse("NaN"),
            Err(JsonError::Invalid { message }) if message == "unexpected character at byte 0",
        ));
        assert!(matches!(
            JsonValue::parse("[1,]"),
            Err(JsonError::Invalid { message }) if message == "unexpected character at byte 3",
        ));
        assert!(matches!(
            JsonValue::parse("{\"a\" 1}"),
            Err(JsonError::Invalid { message }) if message == "unexpected character at byte 5",
        ));
        assert!(matches!(
            JsonValue::parse(r#"{"a":1 "b":2}"#),
            Err(JsonError::Invalid { message }) if message == "unexpected character at byte 7",
        ));
        assert!(matches!(
            JsonValue::parse(r#"{"a":1"#),
            Err(JsonError::Invalid { message }) if message == "unexpected end of input at byte 6",
        ));
        assert!(matches!(
            JsonValue::parse("{1: 2}"),
            Err(JsonError::Invalid { message }) if message == "unexpected character at byte 1",
        ));
        assert!(matches!(
            JsonValue::parse("[1] x"),
            Err(JsonError::Invalid { message }) if message == "unexpected character at byte 4",
        ));

        // Numbers.
        assert!(matches!(
            JsonValue::parse("01"),
            Err(JsonError::Invalid { message }) if message == "unexpected character at byte 1",
        ));
        assert!(matches!(
            JsonValue::parse("-"),
            Err(JsonError::Invalid { message }) if message == "expected a digit at byte 1",
        ));
        assert!(matches!(
            JsonValue::parse("1."),
            Err(JsonError::Invalid { message }) if message == "expected a digit at byte 2",
        ));
        assert!(matches!(
            JsonValue::parse("1e+"),
            Err(JsonError::Invalid { message }) if message == "expected a digit at byte 3",
        ));
        assert!(matches!(
            JsonValue::parse("1e400"),
            Err(JsonError::Invalid { message }) if message == "the number at byte 0 is not finite",
        ));
        assert!(matches!(
            JsonValue::parse("9223372036854775808"),
            Err(JsonError::Invalid { message })
                if message == "the number at byte 0 does not fit in an `i64`",
        ));

        // Strings.
        assert!(matches!(
            JsonValue::parse("\"abc"),
            Err(JsonError::Invalid { message }) if message == "unterminated string at byte 4",
        ));
        assert!(matches!(
            JsonValue::parse("\"a\nb\""),
            Err(JsonError::Invalid { message }) if message == "unescaped control character in string at byte 2",
        ));
        assert!(matches!(
            JsonValue::parse("\"\\x\""),
            Err(JsonError::Invalid { message }) if message == "invalid escape sequence at byte 2",
        ));
        assert!(matches!(
            JsonValue::parse("\"\\u12\""),
            Err(JsonError::Invalid { message }) if message == "invalid unicode escape at byte 3",
        ));
        assert!(matches!(
            JsonValue::parse("\"\\ud800\""),
            Err(JsonError::Invalid { message }) if message == "unpaired surrogate escape at byte 7",
        ));
        assert!(matches!(
            JsonValue::parse("\"\\ud800\\u0041\""),
            Err(JsonError::Invalid { message }) if message == "unpaired surrogate escape at byte 13",
        ));
        assert!(matches!(
            JsonValue::parse("\"\\udc00\""),
            Err(JsonError::Invalid { message }) if message == "unpaired surrogate escape at byte 7",
        ));
    }

    #[test]
    fn test_json_value_parse_nesting_limit() {
        let json = format!("{}{}", "[".repeat(128), "]".repeat(128));
        let expected = (1..128).fold(JsonValue::Array(Vec::new()), |value, _| JsonValue::Array(vec![value]));
        assert_eq!(JsonValue::parse(&json), Ok(expected));
        assert!(matches!(
            JsonValue::parse(&"[".repeat(129)),
            Err(JsonError::Invalid { message }) if message == "nesting exceeds 128 levels at byte 128",
        ));
    }

    #[test]
    fn test_json_value_get() {
        let value = JsonValue::parse("{\"name\": \"f\", \"args\": {}}").unwrap();
        assert_eq!(value.get("name"), Some(&JsonValue::String("f".to_string())));
        assert_eq!(value.get("args"), Some(&JsonValue::Object(Vec::new())));
        assert_eq!(value.get("other"), None);
        assert_eq!(JsonValue::Array(Vec::new()).get("name"), None);
    }

    #[test]
    fn test_json_value_to_json() {
        let value = JsonValue::parse("{\"b\": [1, 2.5, null, true], \"a\": {\"d\": false, \"c\": \"é\"}}").unwrap();
        assert_eq!(
            value.to_json(JsonFormat::Compact),
            Ok("{\"b\":[1,2.5,null,true],\"a\":{\"d\":false,\"c\":\"é\"}}".to_string()),
        );
        assert_eq!(
            value.to_json(JsonFormat::SortedCompact),
            Ok("{\"a\":{\"c\":\"é\",\"d\":false},\"b\":[1,2.5,null,true]}".to_string()),
        );

        // The Python default separators never apply inside strings.
        let value = JsonValue::parse("{\"b\": [1, \"x,y:z\"], \"a\": {}}").unwrap();
        assert_eq!(value.to_json(JsonFormat::Spaced), Ok("{\"b\": [1, \"x,y:z\"], \"a\": {}}".to_string()));
        assert_eq!(value.to_json(JsonFormat::SortedSpaced), Ok("{\"a\": {}, \"b\": [1, \"x,y:z\"]}".to_string()));

        // Strings escape only quotes, backslashes and control characters below `U+0020`.
        assert_eq!(
            JsonValue::String("a\"b\\c\né\u{0}\u{1}\u{b}\u{1f}\u{7f}\t\r\u{8}\u{c}/😀".to_string())
                .to_json(JsonFormat::Compact),
            Ok("\"a\\\"b\\\\c\\né\\u0000\\u0001\\u000b\\u001f\u{7f}\\t\\r\\b\\f/😀\"".to_string()),
        );
    }

    #[test]
    fn test_json_value_to_json_duplicate_keys() {
        let mut entries = (0..20).map(|key| (key.to_string(), JsonValue::Null)).collect::<Vec<_>>();
        entries.push(("0".to_string(), JsonValue::Boolean(true)));
        let value = JsonValue::Array(vec![JsonValue::Object(entries)]);
        assert!(matches!(
            value.to_json(JsonFormat::SortedCompact),
            Err(JsonError::Invalid { message }) if message == "duplicate object key `0`",
        ));
    }

    #[test]
    fn test_json_value_to_json_floats() {
        let cases = [
            (1.0, "1.0"),
            (0.5, "0.5"),
            (-2.5, "-2.5"),
            (-0.0, "-0.0"),
            (123.456, "123.456"),
            (0.1 + 0.2, "0.30000000000000004"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e-7, "1e-07"),
            (1.5e-7, "1.5e-07"),
            (-0.0000123, "-1.23e-05"),
            (1_000_000_000_000_000.0 + 0.25, "1000000000000000.2"),
            (1e15, "1000000000000000.0"),
            (1234567890123456.7, "1234567890123456.8"),
            (1e16, "1e+16"),
            (1.5e300, "1.5e+300"),
            (5e-324, "5e-324"),
        ];
        for (value, expected) in cases {
            assert_eq!(JsonValue::Float(value).to_json(JsonFormat::Compact), Ok(expected.to_string()), "{value:?}");
        }

        assert!(matches!(
            JsonValue::Array(vec![JsonValue::Float(f64::INFINITY)]).to_json(JsonFormat::Compact),
            Err(JsonError::Invalid { message }) if message == "cannot serialize the non-finite float `inf`",
        ));
        assert!(matches!(
            JsonValue::Float(f64::NAN).to_json(JsonFormat::Compact),
            Err(JsonError::Invalid { message }) if message == "cannot serialize the non-finite float `NaN`",
        ));
    }

    #[test]
    fn test_json_value_parse_unique() {
        let json = r#" {"x":[{"x":1},{"\u0078":2}]} "#;
        assert_eq!(JsonValue::parse_unique(json), JsonValue::parse(json));

        // Report the byte offset of the second key without disclosing its name or the value.
        assert!(matches!(
            JsonValue::parse_unique(r#"{"x":[{"x":1,"\u0078":2}]}"#),
            Err(JsonError::Invalid { message }) if message == "duplicate object key at byte 13",
        ));

        // The last key was inserted after the parser started indexing the object.
        let entries = (0..20).map(|key| format!(r#""{key}":0"#)).collect::<Vec<_>>().join(",");
        let json = format!(r#"{{{entries},"19":1}}"#);
        assert!(matches!(
            JsonValue::parse_unique(&json),
            Err(JsonError::Invalid { message }) if message == "duplicate object key at byte 131",
        ));
    }

    #[test]
    fn test_json_value_is_truthy() {
        assert!(!JsonValue::Null.is_truthy());
        assert!(!JsonValue::Boolean(false).is_truthy());
        assert!(!JsonValue::Integer(0).is_truthy());
        assert!(!JsonValue::Float(-0.0).is_truthy());
        assert!(!JsonValue::String(String::new()).is_truthy());
        assert!(!JsonValue::Array(Vec::new()).is_truthy());
        assert!(!JsonValue::Object(Vec::new()).is_truthy());

        assert!(JsonValue::Boolean(true).is_truthy());
        assert!(JsonValue::Integer(-1).is_truthy());
        assert!(JsonValue::Float(0.1).is_truthy());
        assert!(JsonValue::String("false".to_string()).is_truthy());
        assert!(JsonValue::Array(vec![JsonValue::Null]).is_truthy());
        assert!(JsonValue::Object(vec![("a".to_string(), JsonValue::Null)]).is_truthy());
    }

    #[test]
    fn test_json_value_try_from() {
        let value = json!({ "a": [1.5, null, true, "x"], "b": 1 });
        let expected = JsonValue::parse(r#"{"a":[1.5,null,true,"x"],"b":1}"#).unwrap();
        assert_eq!(JsonValue::try_from(value), Ok(expected));

        assert!(matches!(
            JsonValue::try_from(json!([u64::MAX])),
            Err(JsonError::Invalid { message }) if message == "number `18446744073709551615` does not fit in an `i64`",
        ));
    }

    #[test]
    fn test_json_reader_new() {
        for depth in 127..=130 {
            let json = format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
            assert_eq!(read_json(&json, false), JsonValue::parse(&json).map(|_| ()));
            assert_eq!(read_json(&json, true), JsonValue::parse_envelope(&json).map(|_| ()));
        }
    }

    #[test]
    fn test_json_reader_in_string() {
        let mut reader = JsonReader::new(false);
        reader.push(r#"{"k\""#, |_, _| {}).unwrap();
        assert!(reader.in_string());
        reader.push(r#"" : "#, |_, _| {}).unwrap();
        assert!(!reader.in_string());
        reader.push(r#""</s>\u"#, |_, _| {}).unwrap();
        assert!(reader.in_string());
        reader.push(r#"0041"}"#, |_, _| {}).unwrap();
        assert!(!reader.in_string());
    }

    #[test]
    fn test_json_reader_push() {
        let json = r#"{"": ["\u0041\uD83D\uDE00\\\"é", -2.3e+4,true,null,{}]}"#;
        let expected = [
            (ValueDelta::ObjectStart, 0..1),
            (ValueDelta::Key(String::new()), 1..3),
            (ValueDelta::ArrayStart, 5..6),
            (ValueDelta::StringStart, 6..7),
            (ValueDelta::StringContent("A".to_string()), 7..13),
            (ValueDelta::StringContent("😀".to_string()), 13..25),
            (ValueDelta::StringContent("\\".to_string()), 25..27),
            (ValueDelta::StringContent("\"".to_string()), 27..29),
            (ValueDelta::StringContent("é".to_string()), 29..31),
            (ValueDelta::StringEnd, 31..32),
            (ValueDelta::Number("-2.3e+4".to_string()), 34..41),
            (ValueDelta::Boolean(true), 42..46),
            (ValueDelta::Null, 47..51),
            (ValueDelta::ObjectStart, 52..53),
            (ValueDelta::ObjectEnd, 53..54),
            (ValueDelta::ArrayEnd, 54..55),
            (ValueDelta::ObjectEnd, 55..56),
        ];
        for position in (0..=json.len()).filter(|position| json.is_char_boundary(*position)) {
            let mut reader = JsonReader::new(false);
            let mut deltas = Vec::new();
            reader.push(&json[..position], |delta, bytes| deltas.push((delta, bytes))).unwrap();
            let committed = expected
                .iter()
                .take_while(|(delta, bytes)| {
                    bytes.end + usize::from(matches!(delta, ValueDelta::Number(_))) <= position
                })
                .count();
            assert_eq!(deltas, expected[..committed], "first {position} bytes");

            reader.push(&json[position..], |delta, bytes| deltas.push((delta, bytes))).unwrap();
            reader.finish(|_, _| panic!("the document is complete")).unwrap();
            assert_eq!(deltas, expected, "split at byte {position}");
        }
    }

    #[test]
    fn test_json_reader_push_repeated_keys() {
        let mut reader = JsonReader::new(false);
        let mut keys = Vec::new();
        for chunk in [r#"{"x":{"x":0,"\u0"#, r#"078":1},"x":""}"#] {
            reader
                .push(chunk, |delta, _| {
                    if let ValueDelta::Key(key) = delta {
                        keys.push(key);
                    }
                })
                .unwrap();
        }

        // Leave duplicate resolution to the consumer, which sees all keys in source order.
        assert_eq!(keys, ["x", "x", "x", "x"]);
    }

    #[test]
    fn test_json_reader_push_long_string() {
        let mut reader = JsonReader::new(false);
        reader.push("\"", |_, _| {}).unwrap();
        let text = "a".repeat(4096);
        for _ in 0..256 {
            reader.push(&text, |_, _| {}).unwrap();
        }
        assert_eq!(reader.pending.capacity(), 0);
        assert_eq!(reader.escape.capacity(), 0);
    }

    #[test]
    fn test_json_reader_advance_string() {
        let text = "\"\\\n\r\t\x08\x0c\x01é";
        let mut quoted = String::new();
        write_string(text, &mut quoted);

        let mut reader = JsonReader::new(false);
        reader.push("\"", |_, _| {}).unwrap();
        assert!(reader.advance_string(text));
        let mut end = 0;
        reader.push("\"", |_, bytes| end = bytes.end).unwrap();
        assert_eq!(end, quoted.len());
    }

    #[test]
    fn test_json_reader_finish() {
        let mut reader = JsonReader::new(false);
        for chunk in [" ", "-", "1", "e", "+", "3"] {
            reader.push(chunk, |_, _| panic!("the number has no delimiter")).unwrap();
        }
        let mut deltas = Vec::new();
        assert_eq!(reader.finish(|delta, bytes| deltas.push((delta, bytes))), Ok(()));
        assert_eq!(deltas, [(ValueDelta::Number("-1e+3".to_string()), 1..6)]);

        // An unfinished container cannot commit the number at the interruption point.
        let mut reader = JsonReader::new(false);
        reader.push("[1", |_, _| {}).unwrap();
        assert!(matches!(
            reader.finish(|_, _| panic!("missing array delimiter")),
            Err(JsonError::Invalid { message }) if message == "unexpected end of input at byte 2",
        ));
    }

    #[test]
    fn test_json_reader_finish_errors() {
        // Fragmentation and truncation must preserve the complete parser's first error and its document offset.
        for json in [
            r#"{"private":["\uD800\uDC00",false,null,0.12E-2,""]}"#,
            r#"["\uD800\u0041"]"#,
            r#"["\uDC00"]"#,
            r#"["\uD800\x"]"#,
            r#"["\u00é"]"#,
            r#"{"a":"\x"}"#,
            "{\"a\":\"b\nc\"}",
            r#"[1e400]"#,
            r#"[9223372036854775808]"#,
            r#"{"x": -1e+}"#,
            r#"[01]"#,
            r#"[1 2]"#,
            r#"[0,]"#,
            r#"{"x":0,}"#,
            r#"{"x":false}{}"#,
            r#"true false"#,
            r#"{"x":0]"#,
        ] {
            for end in (0..=json.len()).filter(|end| json.is_char_boundary(*end)) {
                let prefix = &json[..end];
                assert_eq!(read_json(prefix, false), JsonValue::parse(prefix).map(|_| ()), "{prefix:?}");
            }
        }
    }
}
