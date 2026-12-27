// Package tokenizer turns text into token ids and back with the byte-level BPE
// vocabulary of a GGUF. `Pre_Type` selects the pre-tokenizer of the model
// family. Special tokens are split first when the caller asks for parsing, a
// piece that is already a vocabulary token skips the merges, and no BOS is added
// unless the GGUF asks for one.
package tokenizer
