//! Pre-interned property names and the well-known symbols.
//!
//! Generated from `quickjs-atom.h`, keeping the upstream identifiers verbatim so
//! that a reader can diff this against the C source name for name. Interning
//! these once per runtime means the hot paths compare property keys by pointer.

#![allow(non_snake_case)]

use crate::string::JsStr;

/// Every property name QuickJS predefines, interned once per runtime.
pub struct Names {
    /// `null`
    pub null: JsStr,
    /// `false`
    pub r#false: JsStr,
    /// `true`
    pub r#true: JsStr,
    /// `if`
    pub r#if: JsStr,
    /// `else`
    pub r#else: JsStr,
    /// `return`
    pub r#return: JsStr,
    /// `var`
    pub var: JsStr,
    /// `this`
    pub this: JsStr,
    /// `delete`
    pub delete: JsStr,
    /// `void`
    pub void: JsStr,
    /// `typeof`
    pub r#typeof: JsStr,
    /// `new`
    pub new: JsStr,
    /// `in`
    pub r#in: JsStr,
    /// `instanceof`
    pub instanceof: JsStr,
    /// `do`
    pub r#do: JsStr,
    /// `while`
    pub r#while: JsStr,
    /// `for`
    pub r#for: JsStr,
    /// `break`
    pub r#break: JsStr,
    /// `continue`
    pub r#continue: JsStr,
    /// `switch`
    pub switch: JsStr,
    /// `case`
    pub case: JsStr,
    /// `default`
    pub default: JsStr,
    /// `throw`
    pub throw: JsStr,
    /// `try`
    pub r#try: JsStr,
    /// `catch`
    pub catch: JsStr,
    /// `finally`
    pub finally: JsStr,
    /// `function`
    pub function: JsStr,
    /// `debugger`
    pub debugger: JsStr,
    /// `with`
    pub with: JsStr,
    /// `class`
    pub class: JsStr,
    /// `const`
    pub r#const: JsStr,
    /// `enum`
    pub r#enum: JsStr,
    /// `export`
    pub export: JsStr,
    /// `extends`
    pub extends: JsStr,
    /// `import`
    pub import: JsStr,
    /// `super`
    pub super_: JsStr,
    /// `using`
    pub using: JsStr,
    /// `implements`
    pub implements: JsStr,
    /// `interface`
    pub interface: JsStr,
    /// `let`
    pub r#let: JsStr,
    /// `package`
    pub package: JsStr,
    /// `private`
    pub private: JsStr,
    /// `protected`
    pub protected: JsStr,
    /// `public`
    pub public: JsStr,
    /// `static`
    pub r#static: JsStr,
    /// `yield`
    pub r#yield: JsStr,
    /// `await`
    pub r#await: JsStr,
    /// ``
    pub empty_string: JsStr,
    /// `keys`
    pub keys: JsStr,
    /// `size`
    pub size: JsStr,
    /// `length`
    pub length: JsStr,
    /// `message`
    pub message: JsStr,
    /// `cause`
    pub cause: JsStr,
    /// `errors`
    pub errors: JsStr,
    /// `error`
    pub error: JsStr,
    /// `suppressed`
    pub suppressed: JsStr,
    /// `stack`
    pub stack: JsStr,
    /// `name`
    pub name: JsStr,
    /// `toString`
    pub toString: JsStr,
    /// `toLocaleString`
    pub toLocaleString: JsStr,
    /// `valueOf`
    pub valueOf: JsStr,
    /// `eval`
    pub eval: JsStr,
    /// `prototype`
    pub prototype: JsStr,
    /// `constructor`
    pub constructor: JsStr,
    /// `configurable`
    pub configurable: JsStr,
    /// `writable`
    pub writable: JsStr,
    /// `enumerable`
    pub enumerable: JsStr,
    /// `value`
    pub value: JsStr,
    /// `get`
    pub get: JsStr,
    /// `set`
    pub set: JsStr,
    /// `of`
    pub of: JsStr,
    /// `__proto__`
    pub __proto__: JsStr,
    /// `undefined`
    pub undefined: JsStr,
    /// `number`
    pub number: JsStr,
    /// `boolean`
    pub boolean: JsStr,
    /// `string`
    pub string: JsStr,
    /// `object`
    pub object: JsStr,
    /// `symbol`
    pub symbol: JsStr,
    /// `integer`
    pub integer: JsStr,
    /// `unknown`
    pub unknown: JsStr,
    /// `arguments`
    pub arguments: JsStr,
    /// `callee`
    pub callee: JsStr,
    /// `caller`
    pub caller: JsStr,
    /// `<eval>`
    pub _eval_: JsStr,
    /// `<ret>`
    pub _ret_: JsStr,
    /// `<var>`
    pub _var_: JsStr,
    /// `<arg_var>`
    pub _arg_var_: JsStr,
    /// `<with>`
    pub _with_: JsStr,
    /// `<using_dispose>`
    pub _using_dispose_: JsStr,
    /// `use`
    pub r#use: JsStr,
    /// `dispose`
    pub dispose: JsStr,
    /// `disposeAsync`
    pub disposeAsync: JsStr,
    /// `lastIndex`
    pub lastIndex: JsStr,
    /// `target`
    pub target: JsStr,
    /// `index`
    pub index: JsStr,
    /// `input`
    pub input: JsStr,
    /// `defineProperties`
    pub defineProperties: JsStr,
    /// `apply`
    pub apply: JsStr,
    /// `join`
    pub join: JsStr,
    /// `concat`
    pub concat: JsStr,
    /// `split`
    pub split: JsStr,
    /// `construct`
    pub construct: JsStr,
    /// `getPrototypeOf`
    pub getPrototypeOf: JsStr,
    /// `setPrototypeOf`
    pub setPrototypeOf: JsStr,
    /// `isExtensible`
    pub isExtensible: JsStr,
    /// `preventExtensions`
    pub preventExtensions: JsStr,
    /// `has`
    pub has: JsStr,
    /// `deleteProperty`
    pub deleteProperty: JsStr,
    /// `defineProperty`
    pub defineProperty: JsStr,
    /// `getOwnPropertyDescriptor`
    pub getOwnPropertyDescriptor: JsStr,
    /// `ownKeys`
    pub ownKeys: JsStr,
    /// `add`
    pub add: JsStr,
    /// `done`
    pub done: JsStr,
    /// `next`
    pub next: JsStr,
    /// `values`
    pub values: JsStr,
    /// `source`
    pub source: JsStr,
    /// `flags`
    pub flags: JsStr,
    /// `global`
    pub global: JsStr,
    /// `unicode`
    pub unicode: JsStr,
    /// `raw`
    pub raw: JsStr,
    /// `rawJSON`
    pub rawJSON: JsStr,
    /// `new.target`
    pub new_target: JsStr,
    /// `this.active_func`
    pub this_active_func: JsStr,
    /// `<home_object>`
    pub home_object: JsStr,
    /// `<computed_field>`
    pub computed_field: JsStr,
    /// `<static_computed_field>`
    pub static_computed_field: JsStr,
    /// `<class_fields_init>`
    pub class_fields_init: JsStr,
    /// `<brand>`
    pub brand: JsStr,
    /// `#constructor`
    pub hash_constructor: JsStr,
    /// `as`
    pub r#as: JsStr,
    /// `from`
    pub from: JsStr,
    /// `fromAsync`
    pub fromAsync: JsStr,
    /// `meta`
    pub meta: JsStr,
    /// `*default*`
    pub _default_: JsStr,
    /// `*`
    pub _star_: JsStr,
    /// `Module`
    pub Module: JsStr,
    /// `then`
    pub then: JsStr,
    /// `resolve`
    pub resolve: JsStr,
    /// `reject`
    pub reject: JsStr,
    /// `promise`
    pub promise: JsStr,
    /// `proxy`
    pub proxy: JsStr,
    /// `revoke`
    pub revoke: JsStr,
    /// `async`
    pub r#async: JsStr,
    /// `exec`
    pub exec: JsStr,
    /// `groups`
    pub groups: JsStr,
    /// `indices`
    pub indices: JsStr,
    /// `status`
    pub status: JsStr,
    /// `reason`
    pub reason: JsStr,
    /// `globalThis`
    pub globalThis: JsStr,
    /// `bigint`
    pub bigint: JsStr,
    /// `not-equal`
    pub not_equal: JsStr,
    /// `timed-out`
    pub timed_out: JsStr,
    /// `ok`
    pub ok: JsStr,
    /// `toJSON`
    pub toJSON: JsStr,
    /// `maxByteLength`
    pub maxByteLength: JsStr,
    /// `zip`
    pub zip: JsStr,
    /// `zipKeyed`
    pub zipKeyed: JsStr,
    /// `Object`
    pub Object: JsStr,
    /// `Array`
    pub Array: JsStr,
    /// `Error`
    pub Error: JsStr,
    /// `Number`
    pub Number: JsStr,
    /// `String`
    pub String: JsStr,
    /// `Boolean`
    pub Boolean: JsStr,
    /// `Symbol`
    pub Symbol: JsStr,
    /// `Arguments`
    pub Arguments: JsStr,
    /// `Math`
    pub Math: JsStr,
    /// `JSON`
    pub JSON: JsStr,
    /// `Date`
    pub Date: JsStr,
    /// `Function`
    pub Function: JsStr,
    /// `GeneratorFunction`
    pub GeneratorFunction: JsStr,
    /// `ForInIterator`
    pub ForInIterator: JsStr,
    /// `RegExp`
    pub RegExp: JsStr,
    /// `ArrayBuffer`
    pub ArrayBuffer: JsStr,
    /// `SharedArrayBuffer`
    pub SharedArrayBuffer: JsStr,
    /// `Uint8ClampedArray`
    pub Uint8ClampedArray: JsStr,
    /// `Int8Array`
    pub Int8Array: JsStr,
    /// `Uint8Array`
    pub Uint8Array: JsStr,
    /// `Int16Array`
    pub Int16Array: JsStr,
    /// `Uint16Array`
    pub Uint16Array: JsStr,
    /// `Int32Array`
    pub Int32Array: JsStr,
    /// `Uint32Array`
    pub Uint32Array: JsStr,
    /// `BigInt64Array`
    pub BigInt64Array: JsStr,
    /// `BigUint64Array`
    pub BigUint64Array: JsStr,
    /// `Float16Array`
    pub Float16Array: JsStr,
    /// `Float32Array`
    pub Float32Array: JsStr,
    /// `Float64Array`
    pub Float64Array: JsStr,
    /// `DataView`
    pub DataView: JsStr,
    /// `BigInt`
    pub BigInt: JsStr,
    /// `WeakRef`
    pub WeakRef: JsStr,
    /// `FinalizationRegistry`
    pub FinalizationRegistry: JsStr,
    /// `Map`
    pub Map: JsStr,
    /// `Set`
    pub Set: JsStr,
    /// `WeakMap`
    pub WeakMap: JsStr,
    /// `WeakSet`
    pub WeakSet: JsStr,
    /// `Iterator`
    pub Iterator: JsStr,
    /// `Iterator Concat`
    pub IteratorConcat: JsStr,
    /// `Iterator Helper`
    pub IteratorHelper: JsStr,
    /// `Iterator Wrap`
    pub IteratorWrap: JsStr,
    /// `Map Iterator`
    pub Map_Iterator: JsStr,
    /// `Set Iterator`
    pub Set_Iterator: JsStr,
    /// `Array Iterator`
    pub Array_Iterator: JsStr,
    /// `String Iterator`
    pub String_Iterator: JsStr,
    /// `RegExp String Iterator`
    pub RegExp_String_Iterator: JsStr,
    /// `Generator`
    pub Generator: JsStr,
    /// `Proxy`
    pub Proxy: JsStr,
    /// `Promise`
    pub Promise: JsStr,
    /// `PromiseResolveFunction`
    pub PromiseResolveFunction: JsStr,
    /// `PromiseRejectFunction`
    pub PromiseRejectFunction: JsStr,
    /// `AsyncFunction`
    pub AsyncFunction: JsStr,
    /// `AsyncFunctionResolve`
    pub AsyncFunctionResolve: JsStr,
    /// `AsyncFunctionReject`
    pub AsyncFunctionReject: JsStr,
    /// `AsyncGeneratorFunction`
    pub AsyncGeneratorFunction: JsStr,
    /// `AsyncGenerator`
    pub AsyncGenerator: JsStr,
    /// `EvalError`
    pub EvalError: JsStr,
    /// `RangeError`
    pub RangeError: JsStr,
    /// `ReferenceError`
    pub ReferenceError: JsStr,
    /// `SyntaxError`
    pub SyntaxError: JsStr,
    /// `TypeError`
    pub TypeError: JsStr,
    /// `URIError`
    pub URIError: JsStr,
    /// `InternalError`
    pub InternalError: JsStr,
    /// `DOMException`
    pub DOMException: JsStr,
    /// `CallSite`
    pub CallSite: JsStr,
    /// `DisposableStack`
    pub DisposableStack: JsStr,
    /// `AsyncDisposableStack`
    pub AsyncDisposableStack: JsStr,
    /// `SuppressedError`
    pub SuppressedError: JsStr,
    /// `<brand>`
    pub Private_brand: JsStr,
}

impl Names {
    /// Intern the full predefined set. Called once during runtime setup.
    pub fn new(intern: &mut dyn FnMut(&str) -> JsStr) -> Names {
        Names {
            null: intern("null"),
            r#false: intern("false"),
            r#true: intern("true"),
            r#if: intern("if"),
            r#else: intern("else"),
            r#return: intern("return"),
            var: intern("var"),
            this: intern("this"),
            delete: intern("delete"),
            void: intern("void"),
            r#typeof: intern("typeof"),
            new: intern("new"),
            r#in: intern("in"),
            instanceof: intern("instanceof"),
            r#do: intern("do"),
            r#while: intern("while"),
            r#for: intern("for"),
            r#break: intern("break"),
            r#continue: intern("continue"),
            switch: intern("switch"),
            case: intern("case"),
            default: intern("default"),
            throw: intern("throw"),
            r#try: intern("try"),
            catch: intern("catch"),
            finally: intern("finally"),
            function: intern("function"),
            debugger: intern("debugger"),
            with: intern("with"),
            class: intern("class"),
            r#const: intern("const"),
            r#enum: intern("enum"),
            export: intern("export"),
            extends: intern("extends"),
            import: intern("import"),
            super_: intern("super"),
            using: intern("using"),
            implements: intern("implements"),
            interface: intern("interface"),
            r#let: intern("let"),
            package: intern("package"),
            private: intern("private"),
            protected: intern("protected"),
            public: intern("public"),
            r#static: intern("static"),
            r#yield: intern("yield"),
            r#await: intern("await"),
            empty_string: intern(""),
            keys: intern("keys"),
            size: intern("size"),
            length: intern("length"),
            message: intern("message"),
            cause: intern("cause"),
            errors: intern("errors"),
            error: intern("error"),
            suppressed: intern("suppressed"),
            stack: intern("stack"),
            name: intern("name"),
            toString: intern("toString"),
            toLocaleString: intern("toLocaleString"),
            valueOf: intern("valueOf"),
            eval: intern("eval"),
            prototype: intern("prototype"),
            constructor: intern("constructor"),
            configurable: intern("configurable"),
            writable: intern("writable"),
            enumerable: intern("enumerable"),
            value: intern("value"),
            get: intern("get"),
            set: intern("set"),
            of: intern("of"),
            __proto__: intern("__proto__"),
            undefined: intern("undefined"),
            number: intern("number"),
            boolean: intern("boolean"),
            string: intern("string"),
            object: intern("object"),
            symbol: intern("symbol"),
            integer: intern("integer"),
            unknown: intern("unknown"),
            arguments: intern("arguments"),
            callee: intern("callee"),
            caller: intern("caller"),
            _eval_: intern("<eval>"),
            _ret_: intern("<ret>"),
            _var_: intern("<var>"),
            _arg_var_: intern("<arg_var>"),
            _with_: intern("<with>"),
            _using_dispose_: intern("<using_dispose>"),
            r#use: intern("use"),
            dispose: intern("dispose"),
            disposeAsync: intern("disposeAsync"),
            lastIndex: intern("lastIndex"),
            target: intern("target"),
            index: intern("index"),
            input: intern("input"),
            defineProperties: intern("defineProperties"),
            apply: intern("apply"),
            join: intern("join"),
            concat: intern("concat"),
            split: intern("split"),
            construct: intern("construct"),
            getPrototypeOf: intern("getPrototypeOf"),
            setPrototypeOf: intern("setPrototypeOf"),
            isExtensible: intern("isExtensible"),
            preventExtensions: intern("preventExtensions"),
            has: intern("has"),
            deleteProperty: intern("deleteProperty"),
            defineProperty: intern("defineProperty"),
            getOwnPropertyDescriptor: intern("getOwnPropertyDescriptor"),
            ownKeys: intern("ownKeys"),
            add: intern("add"),
            done: intern("done"),
            next: intern("next"),
            values: intern("values"),
            source: intern("source"),
            flags: intern("flags"),
            global: intern("global"),
            unicode: intern("unicode"),
            raw: intern("raw"),
            rawJSON: intern("rawJSON"),
            new_target: intern("new.target"),
            this_active_func: intern("this.active_func"),
            home_object: intern("<home_object>"),
            computed_field: intern("<computed_field>"),
            static_computed_field: intern("<static_computed_field>"),
            class_fields_init: intern("<class_fields_init>"),
            brand: intern("<brand>"),
            hash_constructor: intern("#constructor"),
            r#as: intern("as"),
            from: intern("from"),
            fromAsync: intern("fromAsync"),
            meta: intern("meta"),
            _default_: intern("*default*"),
            _star_: intern("*"),
            Module: intern("Module"),
            then: intern("then"),
            resolve: intern("resolve"),
            reject: intern("reject"),
            promise: intern("promise"),
            proxy: intern("proxy"),
            revoke: intern("revoke"),
            r#async: intern("async"),
            exec: intern("exec"),
            groups: intern("groups"),
            indices: intern("indices"),
            status: intern("status"),
            reason: intern("reason"),
            globalThis: intern("globalThis"),
            bigint: intern("bigint"),
            not_equal: intern("not-equal"),
            timed_out: intern("timed-out"),
            ok: intern("ok"),
            toJSON: intern("toJSON"),
            maxByteLength: intern("maxByteLength"),
            zip: intern("zip"),
            zipKeyed: intern("zipKeyed"),
            Object: intern("Object"),
            Array: intern("Array"),
            Error: intern("Error"),
            Number: intern("Number"),
            String: intern("String"),
            Boolean: intern("Boolean"),
            Symbol: intern("Symbol"),
            Arguments: intern("Arguments"),
            Math: intern("Math"),
            JSON: intern("JSON"),
            Date: intern("Date"),
            Function: intern("Function"),
            GeneratorFunction: intern("GeneratorFunction"),
            ForInIterator: intern("ForInIterator"),
            RegExp: intern("RegExp"),
            ArrayBuffer: intern("ArrayBuffer"),
            SharedArrayBuffer: intern("SharedArrayBuffer"),
            Uint8ClampedArray: intern("Uint8ClampedArray"),
            Int8Array: intern("Int8Array"),
            Uint8Array: intern("Uint8Array"),
            Int16Array: intern("Int16Array"),
            Uint16Array: intern("Uint16Array"),
            Int32Array: intern("Int32Array"),
            Uint32Array: intern("Uint32Array"),
            BigInt64Array: intern("BigInt64Array"),
            BigUint64Array: intern("BigUint64Array"),
            Float16Array: intern("Float16Array"),
            Float32Array: intern("Float32Array"),
            Float64Array: intern("Float64Array"),
            DataView: intern("DataView"),
            BigInt: intern("BigInt"),
            WeakRef: intern("WeakRef"),
            FinalizationRegistry: intern("FinalizationRegistry"),
            Map: intern("Map"),
            Set: intern("Set"),
            WeakMap: intern("WeakMap"),
            WeakSet: intern("WeakSet"),
            Iterator: intern("Iterator"),
            IteratorConcat: intern("Iterator Concat"),
            IteratorHelper: intern("Iterator Helper"),
            IteratorWrap: intern("Iterator Wrap"),
            Map_Iterator: intern("Map Iterator"),
            Set_Iterator: intern("Set Iterator"),
            Array_Iterator: intern("Array Iterator"),
            String_Iterator: intern("String Iterator"),
            RegExp_String_Iterator: intern("RegExp String Iterator"),
            Generator: intern("Generator"),
            Proxy: intern("Proxy"),
            Promise: intern("Promise"),
            PromiseResolveFunction: intern("PromiseResolveFunction"),
            PromiseRejectFunction: intern("PromiseRejectFunction"),
            AsyncFunction: intern("AsyncFunction"),
            AsyncFunctionResolve: intern("AsyncFunctionResolve"),
            AsyncFunctionReject: intern("AsyncFunctionReject"),
            AsyncGeneratorFunction: intern("AsyncGeneratorFunction"),
            AsyncGenerator: intern("AsyncGenerator"),
            EvalError: intern("EvalError"),
            RangeError: intern("RangeError"),
            ReferenceError: intern("ReferenceError"),
            SyntaxError: intern("SyntaxError"),
            TypeError: intern("TypeError"),
            URIError: intern("URIError"),
            InternalError: intern("InternalError"),
            DOMException: intern("DOMException"),
            CallSite: intern("CallSite"),
            DisposableStack: intern("DisposableStack"),
            AsyncDisposableStack: intern("AsyncDisposableStack"),
            SuppressedError: intern("SuppressedError"),
            Private_brand: intern("<brand>"),
        }
    }
}

/// Descriptions of the well-known symbols, in `quickjs-atom.h` order.
pub static WELL_KNOWN_SYMBOL_NAMES: &[&str] = &[
    "Symbol.toPrimitive",
    "Symbol.iterator",
    "Symbol.match",
    "Symbol.matchAll",
    "Symbol.replace",
    "Symbol.search",
    "Symbol.split",
    "Symbol.toStringTag",
    "Symbol.isConcatSpreadable",
    "Symbol.hasInstance",
    "Symbol.species",
    "Symbol.unscopables",
    "Symbol.asyncIterator",
    "Symbol.dispose",
    "Symbol.asyncDispose",
];

/// Index of each well-known symbol within [`WELL_KNOWN_SYMBOL_NAMES`] and
/// within [`crate::symbol::WellKnown`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum WellKnownSymbol {
    /// `Symbol.toPrimitive`
    ToPrimitive = 0,
    /// `Symbol.iterator`
    Iterator = 1,
    /// `Symbol.match`
    Match = 2,
    /// `Symbol.matchAll`
    MatchAll = 3,
    /// `Symbol.replace`
    Replace = 4,
    /// `Symbol.search`
    Search = 5,
    /// `Symbol.split`
    Split = 6,
    /// `Symbol.toStringTag`
    ToStringTag = 7,
    /// `Symbol.isConcatSpreadable`
    IsConcatSpreadable = 8,
    /// `Symbol.hasInstance`
    HasInstance = 9,
    /// `Symbol.species`
    Species = 10,
    /// `Symbol.unscopables`
    Unscopables = 11,
    /// `Symbol.asyncIterator`
    AsyncIterator = 12,
    /// `Symbol.dispose`
    Dispose = 13,
    /// `Symbol.asyncDispose`
    AsyncDispose = 14,
}

impl WellKnownSymbol {
    pub const COUNT: usize = 15;

    /// Description string, e.g. `Symbol.iterator`.
    pub fn description(self) -> &'static str {
        WELL_KNOWN_SYMBOL_NAMES[self as usize]
    }

    /// The property name `Symbol.<name>` exposes on the `Symbol` constructor.
    pub fn js_name(self) -> &'static str {
        &WELL_KNOWN_SYMBOL_NAMES[self as usize]["Symbol.".len()..]
    }

    pub fn all() -> &'static [WellKnownSymbol] {
        use WellKnownSymbol::*;
        &[
            ToPrimitive,
            Iterator,
            Match,
            MatchAll,
            Replace,
            Search,
            Split,
            ToStringTag,
            IsConcatSpreadable,
            HasInstance,
            Species,
            Unscopables,
            AsyncIterator,
            Dispose,
            AsyncDispose,
        ]
    }
}

/// Reserved words that are keywords in every context. Matches upstream's
/// `JS_ATOM_LAST_KEYWORD` range, which runs through `using`.
pub static KEYWORDS: &[&str] = &[
    "null",
    "false",
    "true",
    "if",
    "else",
    "return",
    "var",
    "this",
    "delete",
    "void",
    "typeof",
    "new",
    "in",
    "instanceof",
    "do",
    "while",
    "for",
    "break",
    "continue",
    "switch",
    "case",
    "default",
    "throw",
    "try",
    "catch",
    "finally",
    "function",
    "debugger",
    "with",
    "class",
    "const",
    "enum",
    "export",
    "extends",
    "import",
    "super",
    "using",
];

/// Reserved words that are only keywords in strict-mode code. Matches
/// upstream's `JS_ATOM_LAST_STRICT_KEYWORD` range.
pub static STRICT_KEYWORDS: &[&str] = &[
    "implements",
    "interface",
    "let",
    "package",
    "private",
    "protected",
    "public",
    "static",
    "yield",
];

/// Typed array class names, in the order the class IDs are assigned.
pub static TYPED_ARRAY_NAMES: &[&str] = &[
    "Uint8ClampedArray",
    "Int8Array",
    "Uint8Array",
    "Int16Array",
    "Uint16Array",
    "Int32Array",
    "Uint32Array",
    "BigInt64Array",
    "BigUint64Array",
    "Float16Array",
    "Float32Array",
    "Float64Array",
];
