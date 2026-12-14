package bento

// Order matters: keywords sit between Fn and Any, punctuation starts at LParen,
// and every compound assignment directly follows its base operator.
Token_Kind :: enum u8 {
	EOF,
	Ident,
	Int,
	Float,
	String,
	Error,
	Fn,
	If,
	Else,
	For,
	Return,
	Break,
	Continue,
	Kill,
	Demote,
	Enum,
	Domain,
	Struct,
	Feature,
	Interface,
	Type,
	Let,
	Const,
	Import,
	Export,
	Module,
	Using,
	With,
	Requires,
	In,
	Self,
	Thread,
	Simdgroup,
	Workgroup,
	Storage,
	Constant,
	True,
	False,
	Any,
	All,
	LParen,
	RParen,
	LBracket,
	RBracket,
	LBrace,
	RBrace,
	Comma,
	Semi,
	Colon,
	Define,
	Dot,
	DDot,
	IRange,
	XRange,
	Ellipsis,
	Dollar,
	Question,
	Arrow,
	Assign,
	Eq,
	LNot,
	Ne,
	Lt,
	Leq,
	LShift,
	CLShift,
	Gt,
	Geq,
	RShift,
	CRShift,
	Add,
	CAdd,
	Sub,
	CSub,
	Mul,
	CMul,
	Pow,
	CPow,
	Div,
	CDiv,
	Mod,
	CMod,
	BAnd,
	CBAnd,
	LAnd,
	CLAnd,
	BOr,
	CBOr,
	LOr,
	CLOr,
	BXor,
	CBXor,
	At,
	CAt,
	BNot,
}

// Starts marks tokens that begin a declaration or statement, which error
// recovery stops at. Space marks memory space keywords, which are also valid
// field names. Ends marks tokens that close a list item.
Token_Flag :: enum u8 {Starts, Space, Opens, Closes, Ends, Compare, Compound}
Token_Flags :: bit_set[Token_Flag;u8]

Token_Info :: struct {
	text: string,
	precedence: u8,
	flags: Token_Flags,
}

@(rodata)
token_infos := [Token_Kind]Token_Info {
	.EOF = {"end of file", 0, {}},
	.Ident = {"identifier", 0, {}},
	.Int = {"integer", 0, {}},
	.Float = {"float", 0, {}},
	.String = {"string", 0, {}},
	.Error = {"invalid token", 0, {}},
	.Fn = {"fn", 0, {.Starts}},
	.If = {"if", 0, {.Starts}},
	.Else = {"else", 0, {}},
	.For = {"for", 0, {.Starts}},
	.Return = {"return", 0, {.Starts}},
	.Break = {"break", 0, {.Starts}},
	.Continue = {"continue", 0, {.Starts}},
	.Kill = {"kill", 0, {.Starts}},
	.Demote = {"demote", 0, {.Starts}},
	.Enum = {"enum", 0, {.Starts}},
	.Domain = {"domain", 0, {.Starts}},
	.Struct = {"struct", 0, {.Starts}},
	.Feature = {"feature", 0, {.Starts}},
	.Interface = {"interface", 0, {}},
	.Type = {"type", 0, {.Starts}},
	.Let = {"let", 0, {.Starts}},
	.Const = {"const", 0, {.Starts}},
	.Import = {"import", 0, {.Starts}},
	.Export = {"export", 0, {.Starts}},
	.Module = {"module", 0, {.Starts}},
	.Using = {"using", 0, {.Starts}},
	.With = {"with", 0, {}},
	.Requires = {"requires", 0, {}},
	.In = {"in", 0, {}},
	.Self = {"self", 0, {}},
	.Thread = {"thread", 0, {.Space}},
	.Simdgroup = {"simdgroup", 0, {}},
	.Workgroup = {"workgroup", 0, {.Space}},
	.Storage = {"storage", 0, {.Space}},
	.Constant = {"constant", 0, {.Space}},
	.True = {"true", 0, {}},
	.False = {"false", 0, {}},
	.Any = {"any", 0, {}},
	.All = {"all", 0, {}},
	.LParen = {"(", 0, {.Opens}},
	.RParen = {")", 0, {.Closes, .Ends}},
	.LBracket = {"[", 0, {.Opens}},
	.RBracket = {"]", 0, {.Closes, .Ends}},
	.LBrace = {"{", 0, {.Opens}},
	.RBrace = {"}", 0, {.Closes, .Ends}},
	.Comma = {",", 0, {.Ends}},
	.Semi = {";", 0, {.Ends}},
	.Colon = {":", 0, {}},
	.Define = {":=", 0, {}},
	.Dot = {".", 0, {}},
	.DDot = {"..", 0, {}},
	.IRange = {"..=", 0, {}},
	.XRange = {"..<", 0, {}},
	.Ellipsis = {"...", 0, {}},
	.Dollar = {"$", 0, {}},
	.Question = {"?", 0, {}},
	.Arrow = {"->", 0, {}},
	.Assign = {"=", 0, {}},
	.Eq = {"==", 3, {.Compare}},
	.LNot = {"!", 0, {}},
	.Ne = {"!=", 3, {.Compare}},
	.Lt = {"<", 3, {.Compare}},
	.Leq = {"<=", 3, {.Compare}},
	.LShift = {"<<", 5, {}},
	.CLShift = {"<<=", 0, {.Compound}},
	.Gt = {">", 3, {.Compare}},
	.Geq = {">=", 3, {.Compare}},
	.RShift = {">>", 5, {}},
	.CRShift = {">>=", 0, {.Compound}},
	.Add = {"+", 4, {}},
	.CAdd = {"+=", 0, {.Compound}},
	.Sub = {"-", 4, {}},
	.CSub = {"-=", 0, {.Compound}},
	.Mul = {"*", 5, {}},
	.CMul = {"*=", 0, {.Compound}},
	.Pow = {"**", 0, {}},
	.CPow = {"**=", 0, {.Compound}},
	.Div = {"/", 5, {}},
	.CDiv = {"/=", 0, {.Compound}},
	.Mod = {"%", 5, {}},
	.CMod = {"%=", 0, {.Compound}},
	.BAnd = {"&", 5, {}},
	.CBAnd = {"&=", 0, {.Compound}},
	.LAnd = {"&&", 2, {}},
	.CLAnd = {"&&=", 0, {.Compound}},
	.BOr = {"|", 4, {}},
	.CBOr = {"|=", 0, {.Compound}},
	.LOr = {"||", 1, {}},
	.CLOr = {"||=", 0, {.Compound}},
	.BXor = {"^", 4, {}},
	.CBXor = {"^=", 0, {.Compound}},
	.At = {"@", 6, {}},
	.CAt = {"@=", 0, {.Compound}},
	.BNot = {"~", 0, {}},
}

// Token is a lexeme. Its text is source[start:end]. Doc spans the `///` lines
// directly before it. Error tokens carry their message in error.
Token :: struct {
	kind: Token_Kind,
	start, end: u32,
	doc: string,
	error: string,
}

token_name :: proc(kind: Token_Kind) -> string { return token_infos[kind].text }
token_precedence :: proc(kind: Token_Kind) -> int { return int(token_infos[kind].precedence) }
token_has :: proc(kind: Token_Kind, flag: Token_Flag) -> bool { return flag in token_infos[kind].flags }
token_is_keyword :: proc(kind: Token_Kind) -> bool { return kind >= .Fn && kind < .LParen }
token_is_symbol :: proc(kind: Token_Kind) -> bool { return kind >= .LParen }

// compound_base returns the operator a compound assignment applies, as in
// Add for CAdd.
compound_base :: proc(kind: Token_Kind) -> Token_Kind {
	assert(token_has(kind, .Compound))
	return Token_Kind(int(kind) - 1)
}

// keyword_kind returns the keyword kind of text, or Ident.
keyword_kind :: proc(text: string) -> Token_Kind {
	switch text {
	case "fn": return .Fn
	case "if": return .If
	case "else": return .Else
	case "for": return .For
	case "return": return .Return
	case "break": return .Break
	case "continue": return .Continue
	case "kill": return .Kill
	case "demote": return .Demote
	case "enum": return .Enum
	case "domain": return .Domain
	case "struct": return .Struct
	case "feature": return .Feature
	case "interface": return .Interface
	case "type": return .Type
	case "let": return .Let
	case "const": return .Const
	case "import": return .Import
	case "export": return .Export
	case "module": return .Module
	case "using": return .Using
	case "with": return .With
	case "requires": return .Requires
	case "in": return .In
	case "self": return .Self
	case "thread": return .Thread
	case "simdgroup": return .Simdgroup
	case "workgroup": return .Workgroup
	case "storage": return .Storage
	case "constant": return .Constant
	case "true": return .True
	case "false": return .False
	case "any": return .Any
	case "all": return .All
	}
	return .Ident
}
