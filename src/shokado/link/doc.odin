/*
Package link resolves Shokado IR modules and specializes the functions and data
reachable from a selected entry point. Each result owns its storage and must be
initialized and destroyed in place. The input modules may be destroyed once
their corresponding link step returns.

Module IDs identify imports and feature bindings. Zero identifies an anonymous
module. Imported functions use External declarations and imported globals use
declarations with an empty binding. Both use the import's alias, or its name
when the alias is empty.

After specialization, optimize rewrites the module in place. Global DCE may
renumber function and global IDs, so resolve the entry from the updated module
before lowering or collecting reflection. lower_for_target rewrites unsupported
compute operations in place. build_entry_interface collects reflection for one
entry. Descriptor slots remain logical until reflection assigns their final
locations and checks for collisions. The caller owns the reflection slices, and
the module owns all names and types they reference.
*/
package link
