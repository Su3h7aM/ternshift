// Package chat holds the model-independent half of the OpenAI-compatible
// server: it validates chat and completion request bodies, renders the Qwen4,
// LFM3 and Inkling-2 chat templates, and splits generated text into reasoning, content
// and tool calls. It does no I/O and knows nothing about the engine.
//
// json.odin is a JSON reader and writer that keeps object members in document
// order, because templates print tool schemas and arguments in the client's
// order; core:encoding/json stores objects in maps. request.odin turns a body
// into a Request. template.odin renders a conversation into a Prompt whose
// `data` ranges mark request text, so the tokenizer can refuse control tokens
// there. Qwen4 image markers are trusted template literals. Prompt.images
// borrows the request's inline image URIs in marker order.
// multipart.odin splits a multipart/form-data body for the transcription
// endpoint. speech.odin validates `/v1/audio/speech` bodies and template.odin's
// render_lfm3_tts renders the TTS prompt. output.odin parses the output as it streams. inkling2.odin holds the
// Inkling-2 template, whose syntax is a set of control tokens, and its parser.
//
// Every procedure allocates with the allocator it is given, or the context
// allocator; the server gives each request its own arena and frees it whole.
package chat
