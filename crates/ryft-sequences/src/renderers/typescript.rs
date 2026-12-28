//! TypeScript declarations of tools in the prompts of Kimi K2.6.

use std::slice::from_ref;

use crate::renderers::Tool;
use crate::renderers::json::{JsonError, JsonFormat, JsonValue};

// TODO(eaplatanios): Review this module.

/// Returns the TypeScript declaration of each of `tools`, or [`None`] if a schema has no TypeScript form. The
/// declarations are the same as those of `encode_tools_to_typescript_style` in the release of Kimi K2.6, which raises
/// an exception instead of returning [`None`]. The result is also [`None`] if the release would write an array or an
/// object in the syntax of Python (e.g., as a value of an `enum`).
///
/// # Errors
///
/// Returns [`JsonError::Invalid`] if a schema has no JSON form.
pub(super) fn format_declarations(tools: &[Tool]) -> Result<Option<Vec<String>>, JsonError> {
    let mut declarations = Vec::with_capacity(tools.len());
    for tool in tools {
        // The release sorts the keys first, which determines the order of definitions and properties.
        let parameters = JsonValue::parse(&tool.parameters().to_json(JsonFormat::SortedCompact)?)?;
        let Some(declaration) = format_declaration(tool, &parameters) else { return Ok(None) };
        declarations.push(declaration);
    }
    Ok(Some(declarations))
}

/// Formatter for the types in the schema of one tool. It collects the definitions that these types refer to. Its
/// functions return [`None`] if a schema has no TypeScript form.
#[derive(Debug, Default)]
struct TypeFormatter<'o> {
    /// Names and schemas of the definitions so far, in the order in which the release declares them.
    definitions: Vec<(&'o str, &'o JsonValue)>,

    /// Whether a type refers to the entire schema.
    has_root_reference: bool,
}

impl<'o> TypeFormatter<'o> {
    /// Returns the type for `schema`, whose lines after the first one start with `indent`.
    fn format_type(&mut self, schema: &'o JsonValue, indent: &str) -> Option<String> {
        if let Some(reference) = schema.get("$ref") {
            return self.format_reference(reference);
        }

        if let Some(options) = schema.get("anyOf") {
            let options = array(options)?.iter().map(|option| self.format_type(option, indent));
            return Some(options.collect::<Option<Vec<_>>>()?.join(" | "));
        }

        let r#type = schema.get("type");
        if let Some(values) = schema.get("enum") {
            return format_enumeration(array(values)?, r#type);
        }

        match (r#type, schema) {
            (Some(JsonValue::String(name)), _) => match name.as_str() {
                "object" => self.format_object(schema, indent),
                "array" => self.format_array(schema, indent),
                "integer" => Some("number".to_string()),
                name => Some(name.to_string()),
            },
            (Some(JsonValue::Array(names)), _) => format_union(names),
            (None, JsonValue::Boolean(true)) => Some("any".to_string()),
            (None, JsonValue::Boolean(false)) => Some("null".to_string()),
            (None, JsonValue::Object(entries)) if entries.is_empty() => Some("any".to_string()),
            _ => None,
        }
    }

    /// Returns the name of the type that `reference`, the value of `$ref`, refers to.
    fn format_reference(&mut self, reference: &JsonValue) -> Option<String> {
        let JsonValue::String(reference) = reference else { return None };
        if reference == "#" {
            self.has_root_reference = true;
            return Some("parameters".to_string());
        }

        let name = reference.strip_prefix("#/$defs/")?;
        self.definitions.iter().any(|(definition, _)| *definition == name).then(|| name.to_string())
    }

    /// Returns the type for `schema`, the schema of an object. Its required properties come first.
    fn format_object(&mut self, schema: &'o JsonValue, indent: &str) -> Option<String> {
        if let Some(JsonValue::Object(definitions)) = schema.get("$defs") {
            for (name, definition) in definitions {
                match self.definitions.iter_mut().find(|(other, _)| other == name) {
                    Some((_, other)) => *other = definition,
                    None => self.definitions.push((name, definition)),
                }
            }
        }

        let field_indent = format!("{indent}  ");
        let additional_properties = match schema.get("additionalProperties") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Boolean(false)) => Some("never".to_string()),
            Some(schema) => Some(self.format_type(schema, &field_indent)?),
        };
        let mut properties = self.format_properties(schema, &field_indent)?;
        properties.sort_by_key(|(is_required, _)| !is_required);
        let mut fields = properties.into_iter().map(|(_, property)| property).collect::<Vec<_>>();
        fields.extend(additional_properties.map(|r#type| format!("{field_indent}[k: string]: {type}")));
        Some(format_fields(&fields, indent))
    }

    /// Returns the declarations of the properties in `schema`, the schema of an object, each with whether the property
    /// is required. Their lines start with `indent`.
    fn format_properties(&mut self, schema: &'o JsonValue, indent: &str) -> Option<Vec<(bool, String)>> {
        let properties = match schema.get("properties") {
            None => return Some(Vec::new()),
            Some(JsonValue::Object(properties)) => properties,
            Some(_) => return None,
        };
        let required = schema.get("required").map_or(Some(&[][..]), array)?;
        let mut declarations = Vec::with_capacity(properties.len());
        for (name, property) in properties {
            let mut declaration = format_comment(property, indent)?;
            let default = match property.get("default") {
                None | Some(JsonValue::Null) => None,
                Some(value @ JsonValue::Boolean(_)) => format_scalar(value),
                Some(value) => Some(format_json(value)),
            };
            if let Some(default) = default {
                declaration.push_str(&format!("{indent}// Default: {default}\n"));
            }

            let is_required = required.contains(&JsonValue::String(name.clone()));
            let marker = if is_required { "" } else { "?" };
            let r#type = self.format_type(property, indent)?;
            declaration.push_str(&format!("{indent}{name}{marker}: {type}"));
            declarations.push((is_required, declaration));
        }
        Some(declarations)
    }

    /// Returns the type for `schema`, the schema of an array. A comment about the items has its own lines.
    fn format_array(&mut self, schema: &'o JsonValue, indent: &str) -> Option<String> {
        let Some(items) = schema.get("items").filter(|items| items.is_truthy()) else {
            return Some("Array<any>".to_string());
        };
        let item_indent = format!("{indent}  ");
        let comment = format_comment(items, &item_indent)?;
        if comment.is_empty() {
            return Some(format!("Array<{}>", self.format_type(items, indent)?));
        }
        Some(format!("Array<\n{comment}{item_indent}{}\n{indent}>", self.format_type(items, &item_indent)?))
    }
}

/// Returns the declaration of `tool`, whose parameter schema with sorted keys is `parameters`, or [`None`] if the
/// schema has no TypeScript form.
fn format_declaration(tool: &Tool, parameters: &JsonValue) -> Option<String> {
    if parameters.is_truthy() && !matches!(parameters, JsonValue::Object(_)) {
        return None;
    }

    let mut formatter = TypeFormatter::default();
    let mut r#type = formatter.format_object(parameters, "")?;
    let mut declarations = Vec::new();
    if formatter.has_root_reference {
        let properties = formatter.format_properties(parameters, "  ")?;
        let properties = properties.into_iter().map(|(_, property)| property).collect::<Vec<_>>();
        declarations.push(format!("interface parameters {}", format_fields(&properties, "")));
        r#type = "parameters".to_string();
    }

    // The release does not declare definitions that it only finds inside other definitions.
    for (name, definition) in formatter.definitions.clone() {
        if !matches!(definition, JsonValue::Object(_)) {
            return None;
        }
        let r#type = formatter.format_type(definition, "")?;
        let comment = format_lines(description(definition)?, "");
        declarations.push(format!("{comment}interface {name} {type}"));
    }

    let comment = format_lines(tool.description(), "");
    declarations.push(format!("{comment}type {} = (_: {type}) => any;", tool.name()));
    Some(declarations.join("\n"))
}

/// Returns an object type with `fields`, each of which has its own lines.
fn format_fields(fields: &[String], indent: &str) -> String {
    if fields.is_empty() { "{}".to_string() } else { format!("{{\n{}\n{indent}}}", fields.join(",\n")) }
}

/// Returns the type for an enumeration of `values`, or [`None`] if a value does not have `r#type`, the type in its
/// schema.
fn format_enumeration(values: &[JsonValue], r#type: Option<&JsonValue>) -> Option<String> {
    let names = match r#type {
        Some(JsonValue::Array(names)) => names.as_slice(),
        r#type => r#type.map_or(&[][..], from_ref),
    };
    let null = JsonValue::String("null".to_string());
    let names = names.iter().filter(|name| **name != null).collect::<Vec<_>>();
    if names.len() > 1 {
        return None;
    }

    if let Some(JsonValue::String(name)) = names.first() {
        let is_valid = |value: &JsonValue| match name.as_str() {
            "string" => matches!(value, JsonValue::String(_)),
            "number" => matches!(value, JsonValue::Integer(_) | JsonValue::Float(_)),
            "integer" => matches!(value, JsonValue::Integer(_)),
            "boolean" => matches!(value, JsonValue::Boolean(_)),
            _ => true,
        };
        if !values.iter().filter(|value| **value != JsonValue::Null).all(is_valid) {
            return None;
        }
    }

    let values = values.iter().map(|value| match value {
        JsonValue::String(value) => Some(format!("\"{value}\"")),
        value => format_scalar(value),
    });
    Some(values.collect::<Option<Vec<_>>>()?.join(" | "))
}

/// Returns the type for a schema with a list of type names.
fn format_union(names: &[JsonValue]) -> Option<String> {
    let names = names.iter().map(|name| match name {
        JsonValue::String(name) => Some(match name.as_str() {
            "integer" => "number",
            "object" => "{}",
            "array" => "Array<any>",
            name => name,
        }),
        _ => None,
    });
    Some(names.collect::<Option<Vec<_>>>()?.join(" | "))
}

/// Returns the comment lines for the description and the constraints in `schema`, which start with `indent`.
fn format_comment(schema: &JsonValue, indent: &str) -> Option<String> {
    let mut comment = format_lines(description(schema)?, indent);
    let is_other_type = ["$ref", "anyOf", "enum"].iter().any(|key| schema.get(key).is_some());
    let keys: &[&str] = match schema.get("type") {
        Some(JsonValue::String(name)) if !is_other_type => match name.as_str() {
            "string" => &["maxLength", "minLength", "pattern"],
            "number" | "integer" => &["maximum", "minimum"],
            "array" => &["maxItems", "minItems"],
            _ => &[],
        },
        _ => &[],
    };
    let constraints = keys.iter().filter_map(|key| Some((key, schema.get(key)?)));
    let constraints = constraints.map(|(key, value)| Some(format!("{key}: {}", format_scalar(value)?)));
    let constraints = constraints.collect::<Option<Vec<_>>>()?;
    if !constraints.is_empty() {
        comment.push_str(&format!("{indent}// {}\n", constraints.join(", ")));
    }
    Some(comment)
}

/// Returns the comment lines for `text`, which start with `indent`. Empty lines stay empty.
fn format_lines(text: &str, indent: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let lines = text.split('\n');
    lines
        .map(|line| if line.is_empty() { "\n".to_string() } else { format!("{indent}// {line}\n") })
        .collect()
}

/// Returns `value` as Python converts it to a string, or [`None`] for an array or an object, which would have the
/// syntax of Python.
fn format_scalar(value: &JsonValue) -> Option<String> {
    match value {
        JsonValue::Null => Some("None".to_string()),
        JsonValue::Boolean(value) => Some(if *value { "True" } else { "False" }.to_string()),
        JsonValue::Integer(_) | JsonValue::Float(_) => Some(format_json(value)),
        JsonValue::String(value) => Some(value.clone()),
        JsonValue::Array(_) | JsonValue::Object(_) => None,
    }
}

/// Returns `value`, which is part of a parsed schema, in JSON.
fn format_json(value: &JsonValue) -> String {
    value.to_json(JsonFormat::Spaced).expect("a parsed value should have a JSON form")
}

/// Returns the description in `schema`, which is empty if there is none, or [`None`] if it is not a string.
fn description(schema: &JsonValue) -> Option<&str> {
    match schema.get("description") {
        None | Some(JsonValue::Null) => Some(""),
        Some(JsonValue::String(description)) => Some(description),
        Some(_) => None,
    }
}

/// Returns the elements of `value`, or [`None`] if it is not an array.
fn array(value: &JsonValue) -> Option<&[JsonValue]> {
    if let JsonValue::Array(values) = value { Some(values) } else { None }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use super::*;

    /// Returns the declaration of a tool `f` with the parameter schema `parameters`, which is JSON.
    fn declaration(parameters: &str) -> Result<Option<String>, JsonError> {
        let tool = Tool::new("f").with_parameters(JsonValue::parse(parameters).unwrap());
        Ok(format_declarations(&[tool])?.map(|declarations| declarations.concat()))
    }

    #[test]
    fn test_format_declarations() {
        // Recorded with `encode_tools_to_typescript_style` of the release.
        let parameters = r##"{
            "type": "object",
            "description": "Ignored",
            "required": ["stops", "city"],
            "$defs": {
                "Stop": {
                    "type": "object",
                    "description": "A stop",
                    "properties": {
                        "next": {"$ref": "#/$defs/Stop", "description": "Next one"},
                        "kind": {"$ref": "#/$defs/Kind"}
                    }
                },
                "Kind": {"type": "string", "enum": ["a", "b"]}
            },
            "properties": {
                "stops": {"type": "array", "minItems": 1, "maxItems": 9, "items": {"$ref": "#/$defs/Stop"}},
                "city": {
                    "type": "string",
                    "description": "Name — \"é\"\nof the city",
                    "minLength": 1,
                    "maxLength": 80,
                    "pattern": "^\\w+$",
                    "default": "Zürich"
                },
                "days": {"type": "integer", "minimum": 1, "maximum": 7.5, "default": 1},
                "exact": {"type": "boolean", "default": false},
                "tags": {
                    "type": "array",
                    "items": {"type": "string", "description": "Tag"},
                    "default": ["x", {"b": 1, "a": null}]
                },
                "level": {"enum": [1, 2.0, true, null, "x"]},
                "limit": {
                    "anyOf": [
                        {"type": "number", "description": "Lost"},
                        {"type": "null"},
                        {"type": "object", "properties": {"to": {"type": "integer"}}}
                    ]
                },
                "mixed": {"type": ["string", "integer", "object", "array", "null"]},
                "options": {
                    "type": "object",
                    "properties": {"z": {"type": "array"}, "y": {}},
                    "required": ["z"],
                    "additionalProperties": {"type": "number"}
                },
                "closed": {"type": "object", "additionalProperties": false},
                "open": {"type": "object", "additionalProperties": true},
                "any": true
            }
        }"##;
        let plan = Tool::new("plan")
            .with_description("Plan a trip.\n\nAsk first.")
            .with_parameters(JsonValue::parse(parameters).unwrap());
        let expected = indoc! {r#"
            interface Kind "a" | "b"
            // A stop
            interface Stop {
              kind?: Kind,
              // Next one
              next?: Stop
            }
            // Plan a trip.

            // Ask first.
            type plan = (_: {
              // Name — "é"
              // of the city
              // maxLength: 80, minLength: 1, pattern: ^\w+$
              // Default: "Zürich"
              city: string,
              // maxItems: 9, minItems: 1
              stops: Array<Stop>,
              any?: any,
              closed?: {
                [k: string]: never
              },
              // maximum: 7.5, minimum: 1
              // Default: 1
              days?: number,
              // Default: False
              exact?: boolean,
              level?: 1 | 2.0 | True | None | "x",
              limit?: number | null | {
                to?: number
              },
              mixed?: string | number | {} | Array<any> | null,
              open?: {
                [k: string]: any
              },
              options?: {
                z: Array<any>,
                y?: any,
                [k: string]: number
              },
              // Default: ["x", {"a": null, "b": 1}]
              tags?: Array<
                // Tag
                string
              >
            }) => any;"#};
        assert_eq!(
            format_declarations(&[plan, Tool::new("now").with_parameters(JsonValue::Null)]),
            Ok(Some(vec![expected.to_string(), "type now = (_: {}) => any;".to_string()])),
        );
        assert_eq!(format_declarations(&[]), Ok(Some(Vec::new())));
    }

    #[test]
    fn test_format_declarations_root_reference() {
        // The interface has all properties in order and omits `additionalProperties`.
        assert_eq!(
            declaration(
                r##"{
                    "properties": {"left": {"$ref": "#"}, "value": {"type": "integer"}},
                    "required": ["value"],
                    "additionalProperties": false
                }"##,
            ),
            Ok(Some(
                "interface parameters {\n  left?: parameters,\n  value: number\n}\ntype f = (_: parameters) => any;"
                    .to_string()
            )),
        );
    }

    #[test]
    fn test_format_declarations_nested_definitions() {
        // A later definition replaces an earlier one with the same name, and definitions in definitions are omitted.
        assert_eq!(
            declaration(
                r##"{
                    "$defs": {"A": {"type": "string"}, "B": {"type": "object", "$defs": {"C": {"type": "null"}}}},
                    "properties": {
                        "x": {
                            "type": "object",
                            "$defs": {"A": {"type": "integer"}},
                            "properties": {"y": {"$ref": "#/$defs/A"}}
                        }
                    }
                }"##,
            ),
            Ok(Some(
                "interface A number\ninterface B {}\ntype f = (_: {\n  x?: {\n    y?: A\n  }\n}) => any;".to_string()
            )),
        );
    }

    #[test]
    fn test_format_declarations_properties() {
        for (schema, expected) in [
            (r#"{"type": "string", "default": null, "description": null}"#, "x?: string"),
            (r#"{"type": "number", "minimum": 0.5}"#, "// minimum: 0.5\n  x?: number"),
            ("false", "x?: null"),
            (r#"{"type": "object", "additionalProperties": null}"#, "x?: {}"),
            (
                r#"{"additionalProperties": {"type": "object", "properties": {"y": true}}, "type": "object"}"#,
                "x?: {\n    [k: string]: {\n      y?: any\n    }\n  }",
            ),
            (r#"{"type": "array", "items": {}}"#, "x?: Array<any>"),
            (r#"{"type": "array", "prefixItems": [{"type": "string"}], "items": false}"#, "x?: Array<any>"),
            (
                r#"{"type": "array", "items": {"type": "object", "description": "A", "properties": {"y": true}}}"#,
                "x?: Array<\n    // A\n    {\n      y?: any\n    }\n  >",
            ),
            // The limits of an enumeration, a union and a reference are omitted.
            (r#"{"type": "integer", "enum": [1, 2], "maximum": 2}"#, "x?: 1 | 2"),
            (r#"{"type": "string", "anyOf": [{"type": "string"}], "maxLength": 2}"#, "x?: string"),
            (r##"{"type": "string", "$ref": "#", "maxLength": 2}"##, "x?: parameters"),
            (r#"{"type": ["string", "null"], "enum": ["a", null]}"#, "x?: \"a\" | None"),
            (r#"{"type": ["null", "integer"], "enum": [1]}"#, "x?: 1"),
            (r#"{"type": "number", "enum": [1, 1.5]}"#, "x?: 1 | 1.5"),
            (r#"{"type": "boolean", "enum": [true]}"#, "x?: True"),
            (r#"{"enum": []}"#, "x?: "),
        ] {
            let declaration = declaration(&format!(r#"{{"properties": {{"x": {schema}}}}}"#)).unwrap().unwrap();
            assert!(declaration.contains(&format!("{{\n  {expected}\n}}")), "{declaration}");
        }
    }

    #[test]
    fn test_format_declarations_unsupported() {
        for parameters in [
            "[1]",
            r#"{"$defs": {"a": true}}"#,
            r#"{"additionalProperties": 1}"#,
            r#"{"properties": []}"#,
            r#"{"properties": {}, "required": null}"#,
        ] {
            assert_eq!(declaration(parameters), Ok(None), "{parameters}");
        }

        for schema in [
            "1",
            r#"{"oneOf": [{"type": "string"}]}"#,
            r#"{"description": "A"}"#,
            r#"{"type": "string", "description": ["A"]}"#,
            r#"{"type": 1}"#,
            r#"{"type": [1]}"#,
            r#"{"$ref": 1}"#,
            r##"{"$ref": "#/$defs/a"}"##,
            r##"{"$ref": "#/definitions/a"}"##,
            // The values of an enumeration must have its type.
            r#"{"type": "string", "enum": [1]}"#,
            r#"{"type": "number", "enum": ["a"]}"#,
            r#"{"type": "integer", "enum": [1.0]}"#,
            r#"{"type": ["boolean"], "enum": [1]}"#,
            r#"{"type": ["integer", "string"], "enum": [1]}"#,
            // The release would write an array or an object in the syntax of Python.
            r#"{"enum": [[1]]}"#,
            r#"{"enum": [{"a": 1}]}"#,
            r#"{"type": "string", "pattern": {}}"#,
        ] {
            assert_eq!(declaration(&format!(r#"{{"properties": {{"x": {schema}}}}}"#)), Ok(None), "{schema}");
        }

        // One such schema affects all tools.
        let unsupported = Tool::new("f").with_parameters(JsonValue::Integer(1));
        assert_eq!(format_declarations(&[Tool::new("now"), unsupported]), Ok(None));
    }

    #[test]
    fn test_format_declarations_errors() {
        let duplicate_keys = JsonValue::Object(vec![("a".to_string(), JsonValue::Null); 2]);
        assert!(matches!(
            format_declarations(&[Tool::new("f").with_parameters(duplicate_keys)]),
            Err(JsonError::Invalid { .. }),
        ));
    }
}
