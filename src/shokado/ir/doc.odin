/*
Package ir represents typed Bento programs between semantic analysis and code
generation. Modules intern types, names, and constants, and own structured SSA
functions and their entry point declarations.

Initialize a Module in place and keep its address fixed until module_destroy.
The module's arena owns interned data, functions, and all builder-created
storage. Handles start at one and are local to their module or function.
Treat interned records as immutable and use handles across table growth.
Instruction compaction preserves value and block handles and returns an
instruction remapping to the caller.

Diagnostics have an independent arena so they can outlive the module.
Entry_Interface is a reflection view whose slices borrow their producer's
storage. Arena-backed operations assume allocation succeeds.
*/
package ir
