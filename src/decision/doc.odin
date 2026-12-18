// Package decision prepares d1 systemone requests (text and pictures) and
// decodes full-vocabulary logits. Use a request arena as context.allocator
// throughout. Release it together after sending the response, including on
// error. build returns sets in document order. For each set, run one forward
// pass with its tokens and scopes, injecting the encoded picture rows at
// plan.image_spans (scope 0), collecting one row per zero-based position.
// Pass those rows in order across all sets to response.
package decision
