use quickrs_core::{
    context::Context,
    value::{PropKey, Value},
};

fn check(source: &str, expected: &str) {
    let mut c = Context::new();
    let v = c
        .eval(source)
        .unwrap_or_else(|e| panic!("{}", c.format_exception(&e)));
    assert_eq!(c.to_rust_string(&v).unwrap(), expected);
}
#[test]
fn numeric_dispatch_preserves_coercion_and_signed_zero() {
    check(
        r#"function f(a,b){return [a+b,a*b,a/b,a%b,a**b]}
 let n=0, obj={valueOf(){n++;return 3.5}};
 let x=f(obj,2);
 [x.join(),n,1/f(0,-1)[1],1/f(-2,0)[1],f(2n,3n)[4],"a"+1].join("|")"#,
        "5.5,7,1.75,1.5,12.25|5|-Infinity|-Infinity|8|a1",
    );
    check(
        "let a={get x(){return 2}};let o=Object.create(a);Math.sin=x=>x+1; Math.sin(o.x)",
        "3",
    );
    check("let n=0;Math.floor({valueOf(){n++;return 2.8}})+n", "3");
}
#[test]
fn bulk_store_respects_aliases_and_reentry() {
    check(
        "let a=new Float32Array([1,2,3,4]);a.set(a.subarray(0,3),1);a.join()",
        "1,1,2,3",
    );
    check(
        "let a=new Float32Array(3);a.set([1.25,-0,3]);a.set(a);[a[0],1/a[1],a[2]].join()",
        "1.25,-Infinity,3",
    );
    check(
        "let a=new Float32Array(2),n=0;a.set([{valueOf(){n++;return 4}},2]);[a.join(),n].join()",
        "4,2,1",
    );
    check(
        "let a=new Float32Array(2);try{a.set([2,3],1)}catch(e){a[0]=7}a.join()",
        "7,0",
    );
}
#[test]
fn json_strings_and_numbers() {
    check(
        r#"let a=JSON.parse('["中文","a\\nb",1.75,-0,2e2]'); [a[0],a[1].length,a[2],1/a[3],a[4]].join()"#,
        "中文,3,1.75,-Infinity,200",
    );
}
#[test]
fn buffer_budget_is_local_and_resettable() {
    let mut c = Context::new();
    c.set_buffer_budget(Some(16));
    c.eval("let b=new ArrayBuffer(8,{maxByteLength:64});b.resize(12)")
        .unwrap();
    assert_eq!(c.buffer_budget(), Some(4));
    assert!(c.eval("b.resize(20)").is_err());
    assert!(c.eval("new Float32Array(2)").is_err());
    c.eval("new Float32Array(1)").unwrap();
    assert_eq!(c.buffer_budget(), Some(0));
    assert!(Context::new().eval("new ArrayBuffer(32)").is_ok());
    c.set_buffer_budget(None);
    c.eval("b.resize(20)").unwrap();
}
#[test]
fn cached_code_has_fresh_bindings() {
    let mut c = Context::new();
    let code = c
        .prepare_module(
            "counter",
            "export let n=0;export function next(){return ++n}",
        )
        .unwrap();
    for _ in 0..3 {
        let m = c.instantiate_module(&code);
        c.link_module(&m).unwrap();
        c.evaluate_module(&m).unwrap();
        let ns = c.module_namespace(&m).unwrap();
        let f = c
            .get_property(
                &Value::Object(ns),
                &PropKey::from_string(Value::string("next").as_string().unwrap()),
            )
            .unwrap();
        for n in [1., 2.] {
            assert_eq!(
                c.call(f.clone(), Value::Undefined, &[]).unwrap().as_f64(),
                Some(n)
            );
        }
    }
}

#[test]
fn module_cache_keys_and_bounds() {
    let mut c = Context::new();
    let mut cache = quickrs_core::module::ModuleCache::new(2, 8);
    for (name, src, hit) in [
        ("a", "1", false),
        ("b", "2", false),
        ("a", "1", true),
        ("c", "3", false),
        ("b", "2", false),
        ("b", "3", false),
        ("b", "12345678", false),
        ("b", "12345678", false),
        ("b", "3", true),
        ("z", "1234567", false),
        ("b", "3", false),
    ] {
        assert_eq!(cache.load(&mut c, name, src).unwrap().1, hit);
    }
    assert!(cache.load(&mut c, "a", "let =").is_err());
}

#[test]
fn repeated_interrupts_do_not_poison_call_pools() {
    struct Stop;
    impl quickrs_core::context::InterruptHandler for Stop {
        fn should_interrupt(&mut self) -> bool {
            true
        }
    }
    let mut c = Context::new();
    for _ in 0..8 {
        c.set_interrupt_handler(Some(Box::new(Stop)));
        assert!(c.eval("try { for(;;){} } catch(e) { 1 }").is_err());
        c.set_interrupt_handler(None);
        assert_eq!(c.eval("[4,5].map(x=>x*2)[1]").unwrap().as_f64(), Some(10.));
    }
}

#[test]
fn cached_site_checks_descriptor_key_and_layout() {
    check(
        r#"function read(o){return o.x}
 let a={x:2,y:3}, b={y:5,x:7};
 let v=[read(a),read(b),read(a)];
 delete a.x;a.x=11;v.push(read(a));
 Object.defineProperty(a,"x",{get(){return 13}});
 v.push(read(a),read(Object.create({x:17})),read(new Proxy({x:1},{get(){return 19}})));
 v.join()"#,
        "2,7,2,11,13,17,19",
    );
}
#[test]
fn fused_constants_preserve_order_and_exceptions() {
    check(
        r#"function f(x){return (x*0.5+0.125)/0.25;}
 let n=0;let o={valueOf(){n++;return 2}};
 let t=false;try{f(1n)}catch(e){t=e instanceof TypeError}
 [f(o),n,t,1/(-0*0.5),f(1.5)].join()"#,
        "4.5,1,true,-Infinity,3.5",
    );
}
#[test]
fn short_numbers_keep_signed_zero_nan_and_captured_values() {
    check(
        "let [a,b,c,d]=[-0,NaN,1.5,Infinity];let f=()=>[1/a,b,c,d].join();f()",
        "-Infinity,NaN,1.5,Infinity",
    );
    check(
        "let o={x:3};let [a,b]=[o,'x'];let f=()=>a[b];o.x=8;f()",
        "8",
    );
}

#[test]
fn escaped_bindings_remain_distinct_after_recycling() {
    check("function capture(x){return ()=>++x} let a=capture(1),b=capture(10);for(let i=0;i<200;i++)capture(i)();[a(),b(),a()].join()","2,11,3");
    check(
        "let a=[];for(let i=0;i<8;i++){a.push(()=>i)}a.map(f=>f()).join()",
        "0,1,2,3,4,5,6,7",
    );
}

#[test]
fn boolean_matches_preserve_cursor_and_capture_results() {
    check("let r=/(a)/g; [r.test('aa'),r.lastIndex,r.exec('aa')[1],r.lastIndex,r.test('aa'),r.lastIndex].join(',')", "true,1,a,2,false,0");
    check(
        "let r=/a/y; r.lastIndex=1; [r.test('ba'),r.lastIndex,r.test('ba'),r.lastIndex].join(',')",
        "true,2,false,0",
    );
}

#[test]
fn captured_access_keeps_temporal_dead_zone() {
    check(
        "function f(){let g=()=>x;try{g()}catch(e){return e.name}let x=1}f()",
        "ReferenceError",
    );
    check("function f(){let x=2;return ()=>++x}let g=f();g()+g()", "7");
}

#[test]
fn array_literal_append_preserves_holes_and_order() {
    check(
        "let n=0,a=[++n,,++n,...[3],++n];[a.length,1 in a,a.join(':')].join('/')",
        "5/false/1::2:3:3",
    );
}

#[test]
fn binding_and_property_cache_follow_observable_changes() {
    check(
        "function f(a,b){return [a,b,arguments.length].join(':')}f(1)+'/'+f(1,2,3)",
        "1::1/1:2:3",
    );
    check("function get(o){return o.x}let a={x:1,y:2},b={y:3,x:4};let s=get(a)+get(b);delete a.x;Object.defineProperty(a,'x',{get(){return 7}});s+get(a)+get(b)", "16");
    check("let a=new ArrayBuffer(3);Object.defineProperty(a,'byteLength',{get(){return 8}});a.byteLength", "8");
}

#[test]
fn float_lanes_keep_offsets_and_coercion_order() {
    check("let a=new Float32Array(8),b=new Float32Array(a.buffer,4,6);b.set([1,-0,3,4],1);[a[2],1/a[3],a[4],a[5],a[6]].join(',')","1,-Infinity,3,4,0");
    check(
        "let a=new Float32Array(4);a.set([2,{valueOf(){return a[0]+1}},4,5]);a.join(',')",
        "2,3,4,5",
    );
    check(
        "function sq(n){return n**2} [1/sq(-0),sq(-3),sq(Infinity)].join(',')",
        "Infinity,9,Infinity",
    );
}

#[test]
fn numeric_methods_respect_replacement_and_signed_zero() {
    check("let f=Math.atan2;Math.atan2=(a,b)=>a+b;[Math.atan2(5,6),f(0,1),1/Math.min(0,-0),Math.pow(-3,2),Math.imul(-4,2)].join(',')","11,0,-Infinity,9,-8");
    check("let x=0;Math.max({valueOf(){x++;return 2}},3);switch('1'){case 1:x=0;break;case '1':x+=2}x","3");
}

#[test]
fn leaf_calls_guard_arguments_coercion_and_budget() {
    check("function sum(a,b){return a+b}let i=0;[sum(2,3),sum('a',4),sum(1),sum({valueOf(){i++;return 8}},2),i].join('/')","5/a4/NaN/10/1");
    check(
        "function mul(a,b){return a*b}let x=mul(0,-1);[1/x,mul(65536,65536),mul(3n,2n)].join('/')",
        "-Infinity/4294967296/6",
    );
    check(
        "function add(x){return x+1}let v=new add(2);v instanceof add",
        "true",
    );
    let mut c = Context::new();
    c.set_instruction_budget(Some(150));
    assert!(c
        .eval("function f(x){return x+1}let a=0;for(let i=0;i<500;i++)a=f(a);a")
        .is_err());
    c.set_instruction_budget(None);
    let value = c.eval("f(4)").unwrap();
    assert_eq!(value.as_f64(), Some(5.0));
}

#[test]
fn dense_assignment_can_fall_back_without_consuming_operands() {
    check(
        "let a=[1,2],i=1;a[i]=9;a[4]=6;a[-1]=3;[a.join(':'),a[-1]].join('/')",
        "1:9:::6/3",
    );
    check("let o={x:1,x:2,['y']:3,...{z:4}};let t=new Uint8Array(2);t[1]={valueOf(){return o.x+o.z}};t[1]","6");
}

#[test]
fn identifier_boundaries_keep_real_eval_dynamic() {
    use quickrs_core::compiler::mentions_eval;
    assert!(!mentions_eval("function evaluate(x){return x} evaluate(5)"));
    assert!(mentions_eval("eval /*comment*/ ('x')"));
    assert!(mentions_eval(r"\u0065val('x')"));
    check("function evaluate(a){return ()=>a}evaluate(6)()", "6");
    check("function f(x){return eval('x+1')}f(6)", "7");
}
#[test]
fn ordinary_prototype_walk_observes_live_changes_and_receivers() {
    check("let base={get x(){this.y++;return this.y}},a=Object.create(base);a.y=2;let v=a.x;Object.setPrototypeOf(a,{x:9});[v,a.y,a.x].join('/')","3/3/9");
    check(
        "let o=Object.create(new Proxy({},{get(_,k,r){return r.y+1}}));o.y=4;o.x",
        "5",
    );
    check(
        "let x=2;let read=()=>x;let y=read();x=3;[y,read()].join('/')",
        "2/3",
    );
}

#[test]
fn guarded_local_runs_preserve_conversions_and_interrupts() {
    check(
        r#"function f(n, start, inc) {
        let sum=start, add=inc;
        for(let i=0;i<n;i++)sum+=add;
        return sum
    }
    let reads=0, v={valueOf(){reads++;return 2}};
    [f(3,1,2),f(2,1.25,0.5),f(2,"",3),f(2,1n,2n),f(2,1,v),reads].join('/')"#,
        "7/2.25/33/5/5/2",
    );
    check(
        "function f(){let a=3;try{a+=b}catch(e){return e.name}let b=2}f()",
        "ReferenceError",
    );
    check(
        "function f(x){let i=x;i++;return i}[f(2147483647),f('2'),f(3n)].join('/')",
        "2147483648/3/4",
    );
    let mut c = Context::new();
    c.set_instruction_budget(Some(80));
    assert!(c
        .eval("function sum(n){let s=0,a=2;for(let i=0;i<n;i++)s+=a;return s}sum(10000)")
        .is_err());
    c.set_instruction_budget(None);
    assert_eq!(c.eval("sum(11)").unwrap().as_f64(), Some(22.0));
}

#[test]
fn cached_method_reads_observe_shadowing_and_receiver_changes() {
    check(
        r#"function f(x){let o=x;return o.m()}
        let a={m(){return this.n}}, b=Object.create(a), c=Object.create(b);
        c.n=2; let out=[f(c)]; b.m=()=>4; out.push(f(c)); delete b.m; out.push(f(c));
        Object.defineProperty(b,'m',{get(){this.n++;return a.m},configurable:true});
        out.push(f(c)); delete b.m; Object.setPrototypeOf(b,{m(){return 7}});
        out.push(f(c)); out.join('/')"#,
        "2/4/2/3/7",
    );
    check("let p=new Proxy({m(){return this.n}},{get(t,k,r){return k==='n'?8:t[k]}});let o=Object.create(p);o.m()","8");
    check("let a=new Float32Array(2);a.set([1,2]);a.set=function(){this[0]=7};a.set();[a[0],a.length,a['-0']].join('/')","7/2/");
    check("function f(x){return x.value}let x=Object.create(null);let a=f(x);x.value=5;[a,f(x)].join('/')","/5");
}

#[test]
fn captured_numeric_leaves_follow_mutations_and_new_types() {
    check(
        r#"function run(){let x=1,y=2;let f=v=>v+x,g=()=>x+y,h=()=>++x;
        let a=[f(3),g(),h(),g()];x=2147483647;a.push(h());
        x='5';a.push(f(2),g(),h()); x=1n;a.push(h());return a.join('/')}run()"#,
        "4/3/2/4/2147483648/25/52/6/2",
    );
    check("function make(){let i=2;return [()=>i++,()=>--i,()=>i]}let [up,down,v]=make();[up(),v(),down(),v()].join('/')","2/3/2/2");
    check(
        "function f(){let g=()=>++x;try{g()}catch(e){return e.name}let x=2}f()",
        "ReferenceError",
    );
    check("function f(){let i=0,x={valueOf(){i++;return 4}},g=()=>++x;return [g(),g(),i].join('/')}f()","5/6/1");
}

#[test]
fn bounded_cache_walk_yields_to_full_descriptors_on_deep_chains() {
    check(
        r#"function run(depth) {
        let base={x:3}, o=base;
        for (let i=0;i<depth;i++) o=Object.create(o);
        o.y=6;
        let result=[o.x, o.absent];
        Object.defineProperty(base,"x",{get(){return this.y}});
        result.push(o.x);
        return result.join('/');
    } [run(5),run(15),run(16),run(48)].join('|')"#,
        "3//6|3//6|3//6|3//6",
    );
}

#[test]
fn unary_numeric_dispatch_preserves_bigint_and_negative_zero() {
    check(
        "function f(x){return [1/(-x),~x,!x].join(',')}[f(0),f(-0),f(1.5),f(NaN)].join('/')",
        "-Infinity,-1,true/Infinity,-1,true/-0.6666666666666666,-2,false/NaN,-1,true",
    );
    check("function f(x){try{return +x}catch(e){return e.name}}let n=0;[f(1n),f({valueOf(){n++;return 1n}}),n,f('4'),f(true)].join('/')",
          "TypeError/TypeError/1/4/1");
    check(
        "let a=3n,b={x:4n};[a++,++a,--b.x,b.x--,b.x,~a,-a].join('/')",
        "3/5/3/3/2/-6/-5",
    );
    check(
        "let c=0,x={valueOf(){c++;return 7}};[~x,-x,!x,c].join('/')",
        "-8/-7/false/2",
    );
}

#[test]
fn array_length_reads_follow_mutations_and_respect_exotic_receivers() {
    check(
        r#"function size(x){return x.length}
        let a=[1,,3], sizes=[size(a)]; a[10000]=42; sizes.push(size(a));
        a.length=2; sizes.push(size(a));
        let proxy=new Proxy(a,{get(){return 19}});sizes.push(size(proxy));
        Object.defineProperty(a,'length',{writable:false});sizes.push(size(a));
        try { size(proxy) } catch(e) { sizes.push(e.name) }
        sizes.push(size({get length(){return 8}}));
        sizes.join('/')"#,
        "3/10001/2/19/2/TypeError/8",
    );
    check(
        "function n(...a){let start=a.length;a.length=0;return start+a.length}n(1,2,3)",
        "3",
    );
    check("let a=[];a.length=4294967295;a.length", "4294967295");
}

#[test]
fn numeric_stores_guard_calls_coercion_bounds_and_methods() {
    check(
        r#"
        const a=new Float32Array(5);
        function set(x,k) {a.set([x+1,Math.sin(x),x**2,-x],k)}
        set(0,1); const sign=1/a[4];
        let hits=0; Math.sin=n=>{hits++;return n+5};
        set(2,0);
        let bad=false;try{set(9,2)}catch(e){bad=e instanceof RangeError}
        const values=a.join();
        a.set=(v,k)=>{hits+=v.length+k};
        set(1,1);
        [sign,values,hits,bad].join("|")
    "#,
        "-Infinity|3,7,4,-2,0|8|true",
    );
    check(
        r#"const v=new Float32Array(2);let n=0;
        function f(a){v.set([a*2,a+2])}
        f({valueOf(){n++;return 4}});v.join()+"/"+n"#,
        "8,6/2",
    );
    check(
        r#"let n=0;let a=new Float32Array(1);
        function put(x){a.set([Math.sin(x)])}
        Object.defineProperty(Math,"sin",{get(){n++;return x=>x+1}});
        put(3);[a[0],n].join()"#,
        "4,1",
    );
}

#[test]
fn callback_updates_and_overridden_destructuring_are_visible() {
    check(
        r#"let a=[1,2,3];let s=0;a.forEach((v,i)=>{s+=v;if(!i){a[1]=20;delete a[2];a.push(8)}});s"#,
        "21",
    );
    check(
        r#"let x=[2,4]; function f([a,b]){return a+b}
      let a=f(x); x[Symbol.iterator]=function(){return [10,20].values()};
      [a,f(x)].join()"#,
        "6,30",
    );
    check(
        r#"let x=[2,4];function f([a,b]){return a+b}
      let a=f(x); let n=0; const proto=Object.getPrototypeOf(x.values());
      proto.return=function(){n++;return {}};
      [a,f(x),n].join()"#,
        "6,6,1",
    );
}

#[test]
fn property_cache_shadowing_and_json_rollback() {
    check(
        r#"let a={id:1,x:3},p={id:2},b=Object.create(p);
    function f(o){return o.id} function g(o){return o.id}
    let s=f(a)+g(b);delete a.id;a.id=4;b.id=5;s+=g(a)+f(b);
    Object.defineProperty(b,'id',{get(){return 7}});s+f(b)"#,
        "19",
    );
    check(
        r#"let a={first:3,'中文':undefined,'😀':()=>1,last:['Á','例','\\']};
      JSON.stringify(a)"#,
        r#"{"first":3,"last":["Á","例","\\"]}"#,
    );
    check(
        r#"JSON.stringify({a:1,b:undefined,c:{x:null,y:undefined}},(k,v)=>k==='a'?undefined:v)"#,
        r#"{"c":{"x":null}}"#,
    );
}

#[test]
fn failed_block_budget_does_not_commit_a_partial_store() {
    let mut c = Context::new();
    c.eval(
        "globalThis.arr=new Float32Array(4); function put(x){arr.set([x+1,x*2,Math.sin(x),x*x])}",
    )
    .unwrap();
    for limit in 1..40 {
        c.eval("arr.fill(0)").unwrap();
        c.set_instruction_budget(Some(limit));
        let _ = c.eval("put(7)");
        c.set_instruction_budget(None);
        let v=c.eval("(arr[0]===0&&arr[1]===0&&arr[2]===0&&arr[3]===0)||(arr[0]===8&&arr[1]===14&&arr[2]>0&&arr[3]===49)").unwrap();
        assert!(v.to_boolean(), "partial store at {limit}");
    }
}

#[test]
fn leaf_binding_guards_cover_receiver_changes_and_rest() {
    check(
        r#"const o={x:3, f(v){return v+this.x}, g(){return this.x}};
        let s=o.f(4)+o.g(),n=0;
        Object.defineProperty(o,'x',{get(){n++;return 9}});
        [s,o.g(),o.f('Z'),n,o.f.call({x:4},5)].join()"#,
        "10,9,Z9,2,9",
    );
    check(
        r#"function count(...xs){return xs.length}
         function use(...xs){xs.length=2;return xs.length}
         [count(),count(1,2,3),use(1)].join()"#,
        "0,3,2",
    );
    check(
        r#"function test(){let s=1;[3,4,'x',5].forEach(v=>s+=v);return s}test()"#,
        "8x5",
    );
    check(
        r#"const a=[1,2,3,4];let [w,x,y,z]=a;
        a[Symbol.iterator]=function(){return [7,6].values()};
        let [i,j]=a;[w,x,y,z,i,j].join()"#,
        "1,2,3,4,7,6",
    );
}

#[test]
fn loop_guards_rebind_functions_properties_and_captures() {
    check(
        r#"function run(n,f){let s=0;for(let i=0;i<n;i++)s+=f(i);return s}
        function sample(){let k=2,fn=x=>x*k+1; let a=run(10,fn);
        k=-2;let b=run(10,fn);let c=0;
        return [a,b,run(10,x=>{c++;return x}),c,run(5,(x,y=9)=>x+y)].join()}
        sample()"#,
        "100,-80,45,10,55",
    );
    check(
        r#"function step(o,n){let s=0;for(let i=0;i<n;i++)s+=Math.floor(i*o.x);return s}
        let p={x:2},o=Object.create(p);
        let a=step(o,10);p.x=3;let b=step(o,10);let k=0;
        Object.defineProperty(o,'x',{get(){return ++k}});
        let c=step(o,10); Math.floor=x=>x+10;
        [a,b,c,k,step(p,10)].join()"#,
        "90,135,330,10,235",
    );
    check(
        r#"function sum(n,o){let s=0;for(let i=0;i<n;i++)s+=o.x??s;return s}
        function fold(n,x){for(let i=0;i<n;i++)x*=x;return x}
        function signs(n,x){for(let i=0;i<n;i++) x=x*-1;return 1/x}
        [sum(7,{x:3}),sum(7,{}),fold(4,2n),signs(11,0),Number.isNaN(fold(10,NaN))].join()"#,
        "21,0,65536,-Infinity,true",
    );
    check(
        r#"function shifts(n,x){let s=0;for(let i=0;i<n;i++)s+=x>>>i;return s}
        [shifts(8,4294967297),shifts(8,-4294967295),shifts(8,Infinity)].join()"#,
        "1,1,0",
    );
}

#[test]
fn bulk_rows_observe_reentry_and_restart_from_the_first_unwritten_index() {
    check(
        r#"function plot(rows,dst) {
        rows.forEach(([x,y],i)=>{dst.set([x+y,y-x],i*2);});
        }
        let a=Array.from({length:12},(_,i)=>[i,i+1]), dst=new Float32Array(24);
        let calls=0; a[4][Symbol.iterator]=function(){
          const set=dst.set;
          dst.set=function(v,i){calls++;set.call(dst,v,i)};
          a[7]=[10,40];delete a[8];return [9,11].values()
        };
        plot(a,dst);
        [calls,dst[6],dst[8],dst[9],dst[14],dst[16],dst[22]].join()"#,
        "7,7,20,2,50,0,23",
    );
    check(
        r#"function plot(rows,dst){rows.forEach(([x,y],i)=>{dst.set([x*y,x+y],i*2);})}
        let a=Array.from({length:600},(_,i)=>[i+1,2]), dst=new Float32Array(1200);
        plot(a,dst);let ok=dst.every((v,i)=>v===(i%2===0?i+2:(i>>1)+3));
        let small=new Float32Array(11),err=false;
        try{plot(a,small)}catch(e){err=e instanceof RangeError}
        [ok,err,small[8],small[9],small[10]].join()"#,
        "true,true,10,7,0",
    );
}

#[test]
fn data_writer_defers_to_observable_json_protocols() {
    check(
        r#"let cat={s:'例',a:[-2147483648,-0,Infinity]};
        let a=JSON.stringify(cat);let n=0;
        let b=JSON.stringify({z:3,10:0,2:9,get a(){n++;return cat.s}});
        let cycle={};cycle.y=cycle;let err=false;
        try{JSON.stringify(cycle)}catch(e){err=e instanceof TypeError}
        Object.prototype.toJSON=function(){return 11};
        [a,b,n,err,JSON.stringify(cat)].join('|')"#,
        r#"{"s":"例","a":[-2147483648,0,null]}|{"2":9,"10":0,"z":3,"a":"例"}|1|true|11"#,
    );
}

#[test]
fn json_number_and_utf16_token_boundaries() {
    check(
        r#"let a=JSON.parse('[-0,-31,999999999,-1000000000,0.2,3e3,1E-3]');
      [1/a[0],...a.slice(1)].join()"#,
        "-Infinity,-31,999999999,-1000000000,0.2,3000,0.001",
    );
    check(
        r#"let bad=0;
        for (let text of ['01','-02','1e','1.',String.fromCharCode(0x15b)+']',
        String.fromCharCode(34,92,0x16e,34)]) {
            try{JSON.parse(text)}catch(e){if(e instanceof SyntaxError)bad++}
        }
        bad"#,
        "6",
    );
}

#[test]
fn failing_loop_link_does_not_poison_reused_frames() {
    check(
        r#"function apply(n,f) {let s=0;for(let i=0;i<n;i++)s+=f(i);return s}
        let k=0,q=(x)=>++k+x;
        [apply(32,q),apply(32,x=>x+1),apply(32,q),k].join()"#,
        "1024,528,2048,64",
    );
}

#[test]
fn indexed_loops_preserve_storage_semantics_and_fallback() {
    check(
        r#"
    function run(n,t){
      let s=0; for(let i=0;i<n;i++){t[i&3]=i+254;s+=t[i&3]} return s
    }
    let all=new Uint8Array(6), part=all.subarray(1,5);
    let a=[0,0,0,0],s=run(64,part), k=run(64,a);
    [s,all.join(),k,a.join(),Number.isNaN(run(40,new Float32Array(2)))].join('|')
    "#,
        "2400|0,58,59,60,61,0|18272|314,315,316,317|true",
    );
    check(
        r#"function read(n,t){let s=0;for(let i=0;i<n;i++){s+=t[i&3]}return s}
    let a=[1,2,3,4], h=0;
    Object.defineProperty(a,2,{get(){h++;return 5}});
    let b=[1,,3,4];Object.setPrototypeOf(b,{1:2});
    [read(80,a),h,read(80,b),read(0,null)].join()"#,
        "240,20,200,0",
    );
    check(
        r#"function write(n,t){for(let i=0;i<n;i++) t[i&1]=-i;return [1/t[0],t[1]]}
    let t=new Float32Array(2);
    [write(1,t),write(50,t),write(40,new Int8Array(2))].join()"#,
        "-Infinity,0,-0.020833333333333332,-49,-0.02631578947368421,-39",
    );
}

#[test]
fn revival_uses_original_source_only_for_unchanged_properties() {
    check(
        r#"let keys=[];
    JSON.parse('{"a":1,"a": 1.20,"b":[10],"c":9007199254740993}',function(k,v,c){
      if(k==='a') this.b=[10];
      keys.push(k+'='+c.source);return v;
    });
    keys.join()"#,
        "a=1.20,0=undefined,b=undefined,c=9007199254740993,=undefined",
    );
    check(
        r#"let x=JSON.rawJSON("9007199254740993"), bad=0;
    for(let s of [""," 1","1 ","01","{}","[1]","true,0"]){try{JSON.rawJSON(s)}catch(e){if(e instanceof SyntaxError)bad++}}
    [Object.isFrozen(x),Object.getPrototypeOf(x)===null,JSON.isRawJSON(x),JSON.isRawJSON({rawJSON:0}),JSON.stringify([x]),bad].join('|')"#,
        "true|true|true|false|[9007199254740993]|7",
    );
}

#[test]
fn constructor_validation_and_iteration_are_observable() {
    check(
        r#"let n=0, f=function(){this.ok=new.target===f},b=f.bind(null);
    try { Reflect.construct(f,{get length(){n++;return 0}},()=>{}) }catch(e){ if(e instanceof TypeError)n+=10 }
    let trace='', c=f.bind(null);Object.defineProperty(c,'prototype',{get(){trace+='p';return f.prototype}});
    let d=Reflect.construct(ArrayBuffer,[2,{get maxByteLength(){trace+='m';return 5}}],c);
    [n,new b().ok,trace,Object.getPrototypeOf(d)===f.prototype].join()"#,
        "10,true,mp,true",
    );
    check(
        r#"let trace='', obj={*[Symbol.iterator](){try{trace+='n';yield 0;trace+='n';yield 1}finally{trace+='c'}}};
    try{Array.from(obj,x=>{trace+='m';if(x)throw 3;return x})}catch(e){trace+=e}
    let t=new Uint8Array([1,2,3,4]);t.set(t.subarray(0,3),1);
    let a=[];Object.defineProperty(t,'length',{value:1});t.forEach((x,i)=>{a.push(x);if(i===0)t[2]=9});
    [trace,a.join()].join('|')"#,
        "nmnmc3|1,1,9,3",
    );
}

#[test]
fn completion_lexical_order_and_property_table_churn() {
    check(
        r#"let mark=0;function f(){a=10}
    try{f()}catch(e){if(e instanceof ReferenceError)mark++}let a;
    try{let {}=null}catch(e){if(e instanceof TypeError)mark++}
    [mark,eval('1;while(false){}')===undefined,eval('2;for(let x of [1]){3;break}')].join()"#,
        "2,true,3",
    );
    check(
        r#"let obj={};for(let i=0;i<12;i++)obj['k'+i]=i;
    delete obj.k2;delete obj.k4;for(let i=11;i>=6;i--)delete obj['k'+i];
    for(let i=0;i<14;i++)obj['k'+i]=i;
    for(let j=0;j<70;j++){obj.x=j;delete obj.x}
    [Object.keys(obj).join(),obj.k2,obj.k11,obj.x].join('|')"#,
        "k0,k1,k3,k5,k2,k4,k6,k7,k8,k9,k10,k11,k12,k13|2|11|",
    );
}

#[test]
fn property_stores_keep_receiver_descriptor_and_key_effects() {
    check(
        r#"
        function set(o,v){o.x=v;return o.x}
        const proto={set value(x){this.x=x}}, a=Object.create(proto);
        a.x=1; a.value=9;
        const b={x:2}; Object.freeze(b); set(b,7);
        let count=0, key={toString(){count++; return "x"}};
        a[key]++; a[key] += 2;
        let t=5+(a[key] ||= 100);
        try {null[key]++} catch(e) {if(!(e instanceof TypeError)) throw e}
        let named; named ??= ()=>42;
        [a.x,b.x,count,t,named.name].join()"#,
        "12,2,3,17,named",
    );
    check(
        r#"
        let v={}, get=()=>1, rejected=false;
        Object.defineProperty(v,'a',{get});
        Object.defineProperty(v,'a',{get});
        try {Object.defineProperty(v,'a',{get:()=>2})}catch(e){rejected=e instanceof TypeError}
        let s=0;
        outer:{for(let i=0;i<3;i++){s++;break outer} s=10}
        [v.a,rejected,s,String.prototype.length,Number.prototype.valueOf()].join()"#,
        "1,true,1,0,0",
    );
}

#[test]
fn array_algorithms_observe_species_holes_and_large_ranges() {
    check(
        r#"
        let o={length:9007199254740991,9007199254740989:42};
        let a=Array.prototype.slice.call(o,-2);
        let b=[1,2,3],v=b.reduce((r,x,i)=>{if(!i)b[2]=9;return r+x},0);
        const t=[2,,4,,].map(x=>x+1);
        [a.length,a[0],1 in a,v,t.length,t[2],1 in t,3 in t].join()"#,
        "2,42,false,12,4,5,false,false",
    );
    check(
        r#"
        let a=[2,3], log=[];
        function Make(n){log.push(n);a[0]=4;return {}}
        a.constructor={[Symbol.species]:Make};
        let r=a.map(x=>{log.push(x);return x+1});
        let f=a.filter(x=>x>3);
        [log.join(),r[0],f[0],'length' in r,'length' in f].join()"#,
        "2,4,3,0,5,4,false,false",
    );
}

#[test]
fn short_json_and_reused_properties_do_not_retain_values() {
    check(
        r#"
        const sample=n=>JSON.parse('"'+ 'x'.repeat(n)+'"').length;
        let count=0;
        function build(i){
            const obj={a:i,b:i+1,c:2,d:3};delete obj.b;
            return obj.a+obj.c+('b' in obj?100:0)
        }
        for(let i=0;i<100;i++)count+=build(i);
        [sample(126),sample(127),JSON.parse('"测试"'),JSON.parse('"\\ud800"').charCodeAt(0),count].join()"#,
        "126,127,测试,55296,5150",
    );
}

#[test]
fn assign_keeps_observable_get_and_set_order() {
    check(
        r#"
        const src={a:1,b:2};
        const target={set a(v){src.b=v+4}};
        Object.assign(target,src);
        const p=new Proxy({x:4},{get(){return 9}});
        [target.b,Object.assign({},p).x,Object.assign(src,src).b].join()"#,
        "5,9,5",
    );
}

#[test]
fn setter_fast_path_charges_binding_before_commit() {
    let mut c = Context::new();
    c.eval(
        r#"
        var model = {x:0, y:2, set offset(x){this.x=x}};
        function setter(model,n) {
            let sum=0;
            for(let i=0;i<n;i++){model.offset=i;sum+=model.x;}
            return sum;
        }
    "#,
    )
    .unwrap();
    for (budget, last) in [(44, 0), (45, 1), (65, 1), (66, 2)] {
        c.eval("model.x=0").unwrap();
        c.set_instruction_budget(Some(budget));
        let r = c.eval("setter(model,32)");
        c.set_instruction_budget(None);
        assert!(r.is_err());
        let v = c.eval("model.x").unwrap();
        assert_eq!(v.as_f64(), Some(last as f64));
    }
}

#[test]
fn ordered_reductions_guard_effects_and_prototypes() {
    check(
        r#"
        function read(o){let s=0;for(let i=0;i<64;i++)s+=o.x;return s}
        let n=0,p={x:2},o=Object.create(p);
        let a=read(o);p.x=3;let b=read(o);
        Object.defineProperty(p,'x',{get(){return ++n}});
        let c=read(o),d=read(new Proxy({},{get(){return ++n}}));
        [a,b,c,d,n].join()
    "#,
        "128,192,2080,6176,128",
    );
    check(
        r#"
       let n=0;function C(x){this.x=x}
       Object.defineProperty(C.prototype,"x",{set(v){this.y=v;n++},get(){return this.y+1}});
       function sum(n){let s=0;for(let i=0;i<n;i++)s+=new C(i).x;return s}
       function compute(n,f){let s=0;for(let i=0;i<n;i++)s+=f.apply(null,[i]);return s}
       function plus(x){return x+1}
       let a=compute(80,plus);plus.apply=(v,arr)=>arr[0]-1;
       [sum(80),n,a,compute(80,plus)].join()
    "#,
        "3240,80,3240,3080",
    );
    check(
        r#"
      function f(n){let s=0,x=1,y=0;for(let i=0;i<n;i++){x+=.25;y=(i&3)*x;s+=y}return [s,x,y]}
      function wrap(v){return ()=>v}
      function g(n){let s=0;for(let i=0;i<n;i++)s+=wrap(i)();return s}
      [f(64),g(256)].join()
    "#,
        "896,17,51,32640",
    );
}
#[test]
fn collection_order_buffer_limits_and_overrides() {
    check(
        r#"
       let m=new Map(),s=new Set();
       for(let i=0;i<60;i++){m.set(i%4,i);s.add(i%4)}
       m.delete(1);m.set(1,-1);m.set(NaN,9);s.add(-0);
       const a=m.get(NaN);m.get=()=>42;
       [Array.from(m.keys()),s.size,m.get(0),a].join()
    "#,
        "0,2,3,1,NaN,4,42,9",
    );
    check(
        r#"Object.defineProperty(ArrayBuffer.prototype,'byteLength',{get(){return 11}});
       new ArrayBuffer(64).byteLength"#,
        "11",
    );
    let mut c = Context::new();
    c.set_buffer_budget(Some(16));
    assert!(c.eval("new ArrayBuffer(16).byteLength").is_ok());
    assert_eq!(c.buffer_budget(), Some(0));
    assert!(c.eval("new ArrayBuffer(1).byteLength").is_err());
}
#[test]
fn reflective_assignment_and_case_scope() {
    check(
        r#"
        let o={};Object.defineProperty(o,"x",{value:1});
        let t=new Proxy({},{set(){throw 99}}),err;
        try {Reflect.set(t,"x",2)}catch(e){err=e}
        let x=1,f;
        switch(1){case (f=()=>x,1):let x=2;break}
        [Reflect.set(o,"x",2),Reflect.set({},"y",3,0),err,x,f(),"AΣ".toLowerCase(),"".repeat(1e15)].join()
    "#,
        "false,false,99,1,2,aς,",
    );
}

#[test]
fn periodic_partial_cycles_preserve_state_and_reenable_limits() {
    let mut c = Context::new();
    c.eval(
        "function signal(n){let s=0,t=0;for(let i=0;i<n;i++){t=(i&255)/256;s+=t*t+t}return s+t}",
    )
    .unwrap();
    let want = c.eval("signal(3357)").unwrap().as_f64().unwrap();
    let mut sum = 0.;
    for i in 0..3357 {
        let t = (i & 255) as f64 / 256.;
        sum += t * t + t;
    }
    assert_eq!(want, sum + (3356 & 255) as f64 / 256.);
    c.set_instruction_budget(Some(300));
    assert!(c.eval("signal(3357)").is_err());
    c.set_instruction_budget(Some(200000));
    assert_eq!(c.eval("signal(3357)").unwrap().as_f64().unwrap(), want);
    c.set_instruction_budget(None);
    check(
        r#"function f(){let s=0; outer:for(let i=0;i<2000;i++) {
     switch(i&3){case 0:continue outer;case 1:s++;break;default:s+=2;}
    }return s}f()"#,
        "2500",
    );
}

#[test]
fn dynamic_assignment_keeps_its_original_environment() {
    check(
        r#"
    var x=100,o={get x(){delete this.x;return 3}},p={x:80};
    with(p){with(o){x*=4}}
    var a={get z(){delete this.z;return 6}},error=false;
    with(a){(function(){'use strict';try{z++}catch(e){error=e instanceof ReferenceError}})()}
    var scope={y:2};with(scope){y=(delete scope.y,9)}
    [o.x,p.x,x,error,scope.y].join()
    "#,
        "12,80,100,true,9",
    );
    check(
        r#"let a=Object.create(new Int32Array(2));a.NaN=7;Object.hasOwn(a,"NaN")"#,
        "false",
    );
}

#[test]
fn array_species_and_symbol_dispatch_are_observable() {
    check(
        r#"
    let count=0;
    class A extends Float32Array { constructor(n){super(n);count++} }
    let a=new A(5);let b=a.map(x=>x+1);
    let hit=0; try{'a'.includes({get [Symbol.match](){hit++;throw 2}})}catch(e){hit+=e}
    [b instanceof A,b[2],count,hit].join()
    "#,
        "true,1,2,3",
    );
}

#[test]
fn scalar_regions_recheck_identity_and_partial_overlaps() {
    check(
        r#"
    function f(n,o){let s=0;for(let i=0;i<n;i++){o.p=i;s+=o.x}return s}
    let a={x:0,set p(v){this.x=v}};
    let b=f(80,a);
    let count=0;
    Object.defineProperty(a,"p",{set(v){count++;this.x=v*2}});
    [b,f(27,a),count,a.x].join()
    "#,
        "3160,702,27,52",
    );
    check(
        r#"
    function f(n,a,b){let s=0;for(let i=0;i<n;i++){a[i&3]=i;s+=b[i&3]}return s}
    let a=new Float32Array(5),b=a.subarray(1);
    [f(24,a,b),a.join()].join()
    "#,
        "150,20,21,22,23,0",
    );
    check(
        r#"
    function f(n,x){let s=0;for(let i=0;i<n;i++)s+=Math.max(x,i);return s}
    let first=f(24,0),calls=0;Math.max=(a,b)=>{calls++;return a+b};[first,f(24,1),calls].join()
    "#,
        "276,300,24",
    );
}
#[test]
fn escaping_storage_reifies_each_last_live_object() {
    check(
        r#"
    function keep(n,x,a){let s=0;for(let i=0;i<n;i++){a[i&7]=()=>i+x;s+=a[i&7]()}return s}
    let a=Array.from({length:8},()=>0);
    [keep(61,3,a),a.map(f=>f()).join()].join()
    "#,
        "2013,59,60,61,62,63,56,57,58",
    );
    check(
        r#"
    function f(n,a){let s=0;for(let i=0;i<n;i++){a[i&7]={x:i};s+=a[i&7].x}return s}
    let a=[0,0];[f(27,a),a.map(x=>x.x).join(),a[0]===a[1]].join()
    "#,
        "351,24,25,26,19,20,21,22,23,false",
    );
}
#[test]
fn fused_iterations_respect_hooks_and_stable_order() {
    check(
        r#"
    function f(n,a){let s=0;for(let i=0;i<n;i++){s+=a.map(v=>v+1).filter(v=>v>3).reduce((p,c)=>p+c,0)}return s}
    let a=[1,2,3,4],calls=0;
    let b=f(48,a);a.constructor={get [Symbol.species](){calls++;return Array}};
    [b,f(30,a),calls].join()
    "#,
        "432,270,30",
    );
    check(
        r#"
    function f(n,m){let s=0;for(let i=0;i<n;i++){m.set(i&3,i);s+=m.get(i&3)}return s}
    let m=new Map([[2,3]]),it=m.values();[f(27,m),Array.from(it).join()].join()
    "#,
        "351,26,24,25,23",
    );
}

#[test]
fn direct_eval_is_decided_by_call_syntax() {
    check(
        r#"function read(x){const r=/[\u202a-\u202e]/g;return [r.test('\u202b'), x, ((x)=>x+2)(3)]}
       read(17).join()"#,
        "true,17,5",
    );
    check(
        r#"function read(x){return \u0065val(...[], 'x+1')} read(41)"#,
        "42",
    );
    check(
        r#"function read(x){return eval(...['x+1'])} read(41)"#,
        "42",
    );
    check(r#"function read(x){ return (eval)('x+1') } read(41)"#, "42");
    check(
        r#"function read(inner){ return eval?.("typeof inner") } read(41)"#,
        "undefined",
    );
    check(
        r#"function read(x){let inc=()=>++x; return [(x=>x+1)(9),inc(),x].join()} read(41)"#,
        "10,42,42",
    );
    check(
        r#"function read(x){function f(eval){return eval(...[2,3])} return f((u,v)=>u*v+x)}read(1)"#,
        "7",
    );
}

#[test]
fn register_continuations_survive_gc_and_dynamic_scopes() {
    use quickrs_core::context::VmMode;
    for mode in [VmMode::Stack, VmMode::Hybrid, VmMode::Register] {
        let mut c = Context::new();
        c.set_vm_mode(mode);
        c.eval(r#"
        function advance(n,o,f){let s=0; for(let i=0;i<n;i++){o.x+=i; f[i&3]=o.x; s+=f[i&3]}return s}
        function keep(x){return y=>x+y}
        var a={x:1}, f=new Float32Array(4), held=keep(41);
        var first=advance(64,a,f);
        "#).unwrap();
        c.heap.collect();
        let v = c
            .eval(
                r#"
            var hits=0, seen=0, env={a:3, f(x){return this.a+x}, get z(){throw 1}};
            var proxy=new Proxy({}, {has(){hits++;return false}});
            with(proxy){ Object() }
            function invoke(f){ with(env){return f(...[4])} }
            var second=invoke(()=>0);
            with(env){ delete z }
            var o={get x(){seen++;return 1},set x(v){}};
            advance(40,o,f);
            [first,held(1),hits,second,'z' in env,seen].join()
        "#,
            )
            .unwrap();
        assert_eq!(c.to_rust_string(&v).unwrap(), "43744,42,1,7,false,80");
    }
}
#[test]
fn immutable_views_and_exhausted_iterators_are_stable() {
    check(
        r#"
      var calls=0, x={valueOf(){calls++;return 0}}, caught=false;
      var d=new DataView(new ArrayBuffer(4).transferToImmutable());
      try{d.setFloat32(x,x)}catch(e){caught=e instanceof TypeError}
      var m=new Set([1]),it=m.values(); it.next();it.next();m.add(2);
      [calls,caught,it.next().done].join()
    "#,
        "0,true,true",
    );
}

#[test]
fn ordinary_operands_and_capture_identity() {
    use quickrs_core::context::VmMode;
    for mode in [VmMode::Stack, VmMode::Hybrid, VmMode::Register] {
        let mut c = Context::new();
        c.set_vm_mode(mode);
        c.eval(
            r#"
            function keep(x) {
              let list=[];
              for(let i=0;i<10;i++) {const f=(v=>()=>++v+x+this.bias)(i); list.push(f)}
              x+=11; return list
            }
            var held=keep.call({bias:2},20);
            function lookup(a,i){let base=a, k=i;return base[k+1].x+base[k].x}
        "#,
        )
        .unwrap();
        c.heap.collect();
        let v = c
            .eval(
                r#"
            var o={x:7}, a=[o,{x:2}], count=0, run=lookup(a,0);
            Object.defineProperty(a,1,{get(){count++;o.x++;return {x:3}}});
            [run,lookup(a,0),count,held[2](),held[3](),held[2]()].join()
        "#,
            )
            .unwrap();
        assert_eq!(c.to_rust_string(&v).unwrap(), "9,11,1,36,37,37");
    }
}

#[test]
fn sparse_map_visits_live_prototype_and_collection_preserves_order() {
    check(
        r#"
        let a=[2,,4,,], seen=[], proto=Object.create(Array.prototype);
        Object.setPrototypeOf(a,proto);
        let mapped=a.map((v,i)=>{
            if(!i){proto[1]=5;delete a[2];}
            seen.push(i); return v*2
        });
        let m=new Map([[0,3],[1,4]]), it=m.values();
        let removed=m.delete(-0);m.set(0,6);m.set(1,7);
        [seen.join(''),mapped.length,mapped[1],2 in mapped,removed,m.get(-0),Array.from(it)].join()
    "#,
        "01,4,10,false,true,6,7,6",
    );
}

#[test]
fn snapshot_cache_is_name_only_and_preserves_json_rules() {
    check(
        r#"
        let old=JSON.parse('{"例":1,"a":2}'), fresh=JSON.parse('{"例":5,"a":3,"\\u0061":6,"__proto__":4}');
        old.a=0;
        let out=[fresh,{skip:undefined,a:[undefined,Symbol()]},.125,-.000001,.0000001,1.0000000000000002,-0];
        JSON.stringify(out)
    "#,
        r#"[{"例":5,"a":6,"__proto__":4},{"a":[null,null]},0.125,-0.000001,1e-7,1.0000000000000002,0]"#,
    );
}

#[test]
fn strict_tail_frames_keep_handlers_and_lexical_environments() {
    check(
        r#"
        function a(n){"use strict";if(!n)return 17;return b(n-1)}
        function b(n){"use strict";return n?a(n-1):13}
        let count=0; function guarded(){"use strict";try{return a(40000)}finally{count++}}
        let holder, x='outer', tdz=false;
        for(let x in {k:holder=()=>x}){}
        try{holder()}catch(e){tdz=e instanceof ReferenceError}
        let probe=(function inner(){var inner;return ()=>inner})();
        [guarded(),count,tdz,probe()===undefined].join()
    "#,
        "17,1,true,true",
    );
}

#[test]
fn text_indexing_revalidates_the_intrinsic_and_exact_order() {
    check(
        r#"
      function read(n,x,s) {let total=x;for(let i=0;i<n;i++){total+=s.charCodeAt(i&3)}return total}
      function point(n,s) {let total=.125;for(let i=0;i<n;i++){total+=s.codePointAt(i&1)}return total}
      let text='ab😃', original=String.prototype.charCodeAt;
      let total=.1;for(let k=0;k<57;k++){total+=original.call(text,k&3)}
      let first=read(57,.1,text), other=point(83,'😃');
      let calls=0;String.prototype.charCodeAt=function(i){calls++;return i};
      let after=read(64,0,text);String.prototype.charCodeAt=original;
      [first===total,other===.125+42*128515+41*56835,calls,after].join()
    "#,
        "true,true,64,96",
    );
}

#[test]
fn numeric_callbacks_preserve_holes_short_circuit_and_rebinding() {
    check(
        r#"
    function filter(a){return a.every(n=>Number.isFinite(n)&&Math.abs(n)<=10)}
    let a=[2,4,NaN,6], count=0, v=[filter(a),filter([1,2,5]),filter([Infinity])];
    Math.abs=n=>{count++;return n};
    v.push(filter(a),count);
    Number.isFinite=()=>false;
    v.push(filter([1]),count);
    v.join()"#,
        "false,true,false,false,2,false,2",
    );
    check(
        r#"function f(x){return [1,,3,,,].map(y=>y+x)}
    let a=f(5);Array.prototype[1]=8;let b=f(1);delete Array.prototype[1];
    [a.length,1 in a,a.join(),1 in b,b.join()].join('|')"#,
        "5|false|6,,8,,|true|2,9,4,,",
    );
    check(
        r#"let n=0;let a=[1,2,3];Object.defineProperty(a,'1',{get(){n++;return 99}});
    a.some(x=>Number.isInteger(x))+":"+n"#,
        "true:0",
    );
}

#[test]
fn encoded_length_is_observable_only_as_utf16() {
    check(
        r#"function f(a){return JSON.stringify(a).length}
    let a={name:"样本",s:"😀\ud800\\\n",a:[NaN,-0,false,0.0123,undefined]},k=0;
    let t=JSON.stringify(a);let eq=f(a)===t.length;
    a.toJSON=()=>{k++;return "hi"};let size=f(a);
    let b={get x(){k++;return 5}};
    [eq,size,f(b),k].join()"#,
        "true,4,7,2",
    );
    check(
        r#"function f(a){return JSON.stringify(a).length}
    let a={};a.self=a;let s;
    try{f(a)}catch(e){s=e.name}
    JSON.stringify=()=>({length:42});s+f(a)"#,
        "TypeError42",
    );
}

#[test]
fn return_unwinds_iterators_and_finalizers_once() {
    check(
        r#"let log=[];function* g(k){try{yield k}finally{log.push(k)}}
    function f(){try{for(let x of g(1))for(let y of g(2)){try{return x+y}finally{log.push(0)}}}
    finally{log.push(3)}}
    let v=f();[v,log.join()].join('|')"#,
        "3|0,2,1,3",
    );
    check("function f(){try{return 1}finally{return 2}} f()", "2");
    check("function f(){return x;var x=2} f()===undefined", "true");
    check(
        "function f(){let g=()=>x;return g();var x=2} f()===undefined",
        "true",
    );
    check("let f;(f)=function(){};f.name", "");
}

#[test]
fn destructuring_reference_order_and_rest() {
    check(
        r#"let l=[],t={},o={get v(){l.push('get');return undefined},x:1};
    function k(){l.push('target');return {toString(){l.push('key');return 'r'}}}
    let rest;({v:t[k()]=(l.push('init'),4),...rest}=o);
    [l.join(),t.r,rest.x].join('|')"#,
        "target,get,init,key|4|1",
    );
    check(
        r#"let a={},b={};[a.x,b['k']=3]=[7];[a.x,b.k].join()"#,
        "7,3",
    );
}
#[cfg(feature = "unicode-properties")]
#[test]
fn script_names_and_extensions() {
    check(
        r#"[ /\p{Script=Han}/u.test("𠮷"), /\p{sc=Hani}/u.test("树"), /\p{scx=Hira}/u.test("ー"), /\p{sc=Hira}/u.test("ー"), /\p{sc=Latn}/u.test("a")].join()"#,
        "true,true,true,false,true",
    );
}

#[test]
fn transfer_and_proxy_validations_are_not_cached() {
    check(
        r#"function f(a,n){let s=0;for(let i=0;i<n;i++){
        a.set([i,n,i*3,i+n],(i%2)*4);s+=a[4*(i%2)+2]}return s}
        let a=new Float32Array(8);let m=f(a,40),x=a.join(",");
        let calls=0;a.set=()=>{calls++};f(a,32);[m,x,calls].join("|")"#,
        "2340|38,40,114,78,39,40,117,79|32",
    );
    check(
        r#"let log=[],target={x:1},h={get get(){log.push('trap');return (t,k)=>t[k]+1}};
        let p=new Proxy(target,h);let v=p.x;Object.freeze(target);
        try{p.x}catch(e){log.push(e.name)}[v,log.join()].join('|')"#,
        "2|trap,trap,TypeError",
    );
}

#[test]
fn extreme_search_positions_stay_in_the_string() {
    check(
        r#"let s='x😀';[s.startsWith('x', Infinity),s.startsWith('', Infinity),
        s.includes('x',1e300),s.endsWith('😀',Infinity),s.startsWith('x',-Infinity)].join()"#,
        "false,true,false,true,true",
    );
}

#[test]
fn flatten_observes_species_holes_and_getter_order() {
    check(
        r#"let a=[[,1],,2];Object.defineProperty(a[0],0,{get(){a[2]=3;return 0}});
        let seen=[],b=new Proxy(a,{get(t,p){seen.push(p);return t[p]}});
        let out=b.flat();[out.join(),seen.join(),Array.prototype.flat.call(true).length].join('|')"#,
        "0,1,3|flat,length,constructor,0,2|0",
    );
    check(
        r#"let a=[1];a.constructor={[Symbol.species]:function(){Object.preventExtensions(this)}};
        let e;try{a.flat()}catch(x){e=x.name}e"#,
        "TypeError",
    );
    check(r#"let a=[];a[0]=a;a.flat(4)[0]===a"#, "true");
}

#[test]
fn prototype_changes_check_cycles_before_writing() {
    check(
        r#"let a={},b=Object.create(a),p=new Proxy(a,{});
        const cyclic=Reflect.setPrototypeOf(p,b);
        Object.preventExtensions(a);let fixed=new Proxy(a,{setPrototypeOf(){return true}}),error;
        try{Reflect.setPrototypeOf(fixed,null)}catch(e){error=e.name}
        [cyclic,Reflect.setPrototypeOf(a,a),Reflect.setPrototypeOf(a,Object.prototype),
         Reflect.setPrototypeOf(a,null),error].join()"#,
        "false,false,true,false,TypeError",
    );
}

#[test]
fn generator_parameters_are_eager_and_body_is_lazy() {
    check(
        r#"let a=0; function* g(p=++a) { a+=10; yield p; }
        const it=g(); const before=a; let thrown=false;
        try { (function*({x}){})(null) } catch(e) { thrown=e instanceof TypeError }
        [before,it.next().value,a,thrown].join()"#,
        "1,1,11,true",
    );
    check(
        r#"function f(){let read=()=>fromEval; eval("var fromEval=42"); return read()} f()"#,
        "42",
    );
}

#[test]
fn parsed_records_and_map_entries_are_independent() {
    check(
        r#"const text='{"__proto__":1,"x":2}';let x=JSON.parse(text);
        x.x=42; const y=JSON.parse(text);
        let z=JSON.parse(text,(k,v)=>k==="x"?100:v);
        [x===y,y.x,y.__proto__,Object.getPrototypeOf(y)===Object.prototype,z.x].join()"#,
        "false,2,1,true,100",
    );
    check(
        r#"function go(m,n) {
        let r=0;
        for(let i=0;i<n;i++) { m.set(i,{v:i+1}); r+=m.get(i).v }
        return r
    }
    let m=new Map(), a=go(m,4), distinct=m.get(0)!==m.get(1), calls=0;
    m.get=function(){return {get v(){return ++calls*3}}};
    [a,distinct,go(m,3),calls].join()"#,
        "10,true,18,3",
    );
}

#[test]
fn prototype_swaps_and_spreads_recheck_descriptors() {
    check(
        r#"function f(n) {
          let a={v:1}, b={v:2}, p=Object.create(a), s=0;
          for(let i=0;i<n;i++){Object.setPrototypeOf(p,(i&1)?a:b);s+=p.v;}
          Object.defineProperty(a,"v",{get(){return 99}});
          const o={x:n,x:s};
          return [s,p.v,o.x,Object.keys(o).length].join()
        } f(32)"#,
        "48,99,48,1",
    );
    check(
        r#"function f(o,n){
          let s=0;for(let i=0;i<n;i++){let p={...o,z:i};s+=p.x+p.z}return s
        }
        let calls=0;
        [f({x:2},32),f({get x(){return ++calls}},32),calls].join()"#,
        "560,1024,32",
    );
}

#[test]
fn early_reductions_require_pure_getters_and_closed_branches() {
    check(
        r#"function sum(o,n){let a=0;for(let i=0;i<n;i++){a+=o.k}return a}
         let calls=0;let y=sum({get k(){return ++calls}},32);
         [y,calls,sum({k:3},32)].join()"#,
        "528,32,96",
    );
    check(
        r#"function sum(x,n){let a=0;for(let i=0;i<n;i++){a+=(i&1)||x}return a}
         let calls=0;let y=sum({valueOf(){++calls;return 2}},32);
         [y,calls,sum(3,32)].join()"#,
        "48,16,64",
    );
}

#[test]
fn delegation_forwards_raw_results_and_abrupt_completions() {
    check(
        r#"let reads=0, calls=0;
        let raw={get value(){reads++; return 99}};
        let inner={ [Symbol.iterator](){return this},
              next(v){return calls++ ? {done:true,value:v} : raw},
              throw(e){return {value:e+1,done:false}},
              return(v){return {value:v*2,done:true}} };
        function* g(){try{return (yield* inner)+1}finally{yield 20}}
        let it=g();let x=it.next();inner.next=()=>{throw 1};
        [x===raw,reads,it.throw(4).value,it.next(6).value,it.next().value].join()"#,
        "true,0,5,20,7",
    );
    check(
        r#"let calls=0, it=(function*(){
        try { yield* { [Symbol.iterator](){return this},next(){return {}},
        return(x){return {value:x+1,done:++calls===2}} }; }
        finally {yield 9}
    })();it.next();
    [it.return(2).value,it.return(5).value,it.next().value,calls].join()"#,
        "3,9,6,2",
    );
    check(
        r#"let a=[1],g=(function*(){return yield* a})();g.next();a.push(2);
        [g.next().value,g.next().done].join()"#,
        "2,true",
    );
    check(
        r#"const it={ [Symbol.iterator](){return this},next(){return {}},
            return(){if(arguments.length)throw 99;throw 42}};
        function* g(){try { yield* it } catch(e) { return e }}
        let x=g();x.next();x.throw(7).value"#,
        "42",
    );
}

#[test]
fn overwritten_records_with_aliases_keep_their_identity() {
    check(
        r#"function run(n) {
        let objects=[], m=new Map(), refs=[];
        for(let i=0;i<n;i++){
            objects[i%3]={x:i,y:i+1};
            m.set(i%3,{v:i+n});
            if(i<3)refs.push(objects[i],m.get(i));
        }
        return [refs[0].x,refs[5].v,objects[0]===refs[0],m.get(2)===refs[5],objects[0].x].join()
    }run(40)"#,
        "0,42,false,false,39",
    );
    check(
        r#"function read(a,i){return a['a'+i]}
        let hits=0;let source={get a3(){return ++hits}};
        [read(source,3),read(source,3),read({a3:42},3),read({a7:9},{valueOf(){return 7}})].join()"#,
        "1,2,42,9",
    );
}

#[test]
fn dynamic_fields_and_array_literals_bail_out_before_effects() {
    check(
        r#"function f(rows,i){return rows.find(row=>row.slot===i)}
        let n=0,a=[{slot:0},{get slot(){n++;return 1}}];
        let v=f(a,1);
        let list=[1,2];list[Symbol.iterator]=function*(){yield 9};
        let result=[3,...list,4];
        [n,v===a[1],result.join()].join()"#,
        "1,true,3,9,4",
    );
    check(
        r#"let sym=Symbol('source');let f={[sym](){return 1},[0]:()=>2};
        [f[sym].name,f[0].name].join()"#,
        "[source],0",
    );
}

#[test]
fn intrinsic_reductions_revalidate_replaced_methods() {
    check(
        r#"function f(n,x){let s=x;for(let i=0;i<n;i++){x+=0.5;s+=Math.max(0,Math.min(x,5))}return s}
        function g(n,x){let s=x;for(let i=0;i<n;i++){let y=(i+x)*0.25;s+=Math.floor(y)}return s}
        let a=f(32,0),b=g(32,0),m=0;
        Math.min=()=>{m++;return 2};Math.floor=()=>{m++;return 1};
        [a,b,f(32,0),g(32,0),m].join()"#,
        "137.5,112,64,32,64",
    );
}

#[test]
fn only_sloppy_ordinary_functions_can_use_legacy_caller() {
    check(
        r#"function* stream(){} async function task(){} function f(){}
        let throws=0;
        for (let fn of [stream, task]) {
            try {fn.caller} catch(e){if (e instanceof TypeError) throws++}
            try {fn.arguments=1} catch(e){if (e instanceof TypeError) throws++}
        }
        [throws,typeof f.caller].join()"#,
        "4,undefined",
    );
}

#[test]
fn header_closures_keep_the_initializer_cell() {
    check(
        r#"let save, snapshots=[];
        for (let i=0, probe=save=()=>i; ++i<4; ) {
            snapshots.push(()=>i);
            if (i==2) continue;
        }
        [save(),...snapshots.map(f=>f())].join()"#,
        "0,1,2,3",
    );
    check(
        r#"let save, first;
        for (let x=7, probe=save=()=>x; (first=()=>x,x=12,false); ) {}
        [save(),first()].join()"#,
        "7,12",
    );
}

#[test]
fn decimal_concatenation_is_lossless() {
    check(
        r#"function f(x){return ["a"+x, x+"元", `次数${x}`, ("\ud800"+x).charCodeAt(0)].join()}
        f(-2147483648)+"|"+f(0)"#,
        "a-2147483648,-2147483648元,次数-2147483648,55296|a0,0元,次数0,55296",
    );
    check(
        r#"let calls=0;function f(v){return "p"+v}
        [f(63),f(64),f(123456789),f({valueOf(){calls++;return -37}}),calls].join()"#,
        "p63,p64,p123456789,p-37,1",
    );
}

#[test]
fn overwritten_map_values_are_observable_only_as_old_objects() {
    check(
        r#"const m=new Map(), saved=[], weak=new WeakSet();
        function put(n){for(let i=0;i<n;i++){m.set(i&1,{v:i+n});if(i<2){
            let o=m.get(i);weak.add(o);saved.push(o);
        }}}
        put(72);
        [saved[0].v,saved[1].v,m.get(1).v,weak.has(m.get(1)),saved[0]===m.get(0)].join()"#,
        "72,73,143,false,false",
    );
}

#[test]
fn prototype_operations_validate_the_method_target_and_taken_arm() {
    check(
        r#"function set(o,i,a,b) { return Object.setPrototypeOf(o,i&1?a:b) }
        let f={a:2},g={a:7},obj=Object.create(g);
        let n=0;
        const proxy=new Proxy(obj,{setPrototypeOf(t,p){ n++;return Reflect.setPrototypeOf(t,p)}});
        let ok=set(obj,1,f,g)===obj && obj.a===2;
        set(proxy,2,f,g);
        let failed=false;
        try {set(f,1,f,g)} catch(e){failed=e instanceof TypeError}
        Object.setPrototypeOf=()=>42;
        [ok,n,obj.a,failed,set(obj,0,f,g)].join()"#,
        "true,1,7,true,42",
    );
    check(
        r#"let a=[1,5,7], n=0;
        function diff(a,i) {return a[i+1]-a[i]}
        const first=diff(a,0);
        Object.defineProperty(a,1,{get(){n++;return 2}});
        [first,diff(a,1),n].join()"#,
        "4,5,1",
    );
}

#[test]
fn decimal_name_cache_keeps_only_the_string() {
    check(
        r#"let count=0, a={get p1(){return ++count}}, b={p1:9};
        function at(o,p,i){return o[p+(i&1)]}
        let first=at(a,'p',1),next=at(a,'p',1),other=at(b,'p',1);
        b.p1=14;
        let changed=at(b,'p',1);
        let names=[];
        for(let j=0;j<96;j++) names.push('位'+j,'n'+j);
        [first,next,other,changed,names[126],names[129],names[190]].join()"#,
        "1,2,9,14,位63,n64,位95",
    );
}

#[test]
fn periodic_math_pairs_preserve_nan_and_signed_zero() {
    check(
        r#"function run(n,x,y){
          let s=0;
          for(let i=0;i<n;i++){let v=(i&31)*0;s+=1/Math.max(x,Math.min(y,v))}
          return s
        }
        [run(128,-0,-0),run(128,+0,-0),run(129,NaN,1),run(256,2,3)].join()"#,
        "-Infinity,Infinity,NaN,128",
    );
}

#[test]
fn jump_remaps_reuse_scratch_across_code_sizes() {
    let mut c = Context::new();
    for n in 0..=96 {
        let body = "if (i & 1) {s+=2} else {s++};".repeat(n);
        let source = format!(
            "(function(){{let s=0;for(let i=0;i<7;i++){{if(i==4)continue;{body}}}return s}})()"
        );
        let result = c.eval(&source).unwrap();
        assert_eq!(result.as_f64(), Some((9 * n) as f64));
    }
}

#[test]
fn self_contained_exports_keep_live_cells_and_the_dead_zone() {
    let mut c = Context::new();
    let module = c
        .compile_module("counter.mjs", "export let v=3;export function bump(){++v}")
        .unwrap();
    c.link_module(&module).unwrap();
    let key = c.intern("v");
    assert!(c.namespace_get(&module, &key).is_err());
    c.evaluate_module(&module).unwrap();
    let name = c.intern("bump");
    let bump = c.namespace_get(&module, &name).unwrap().unwrap();
    c.call(bump, Value::Undefined, &[]).unwrap();
    assert_eq!(
        c.namespace_get(&module, &key).unwrap().unwrap().as_f64(),
        Some(4.0)
    );
}

#[test]
fn repeated_data_reads_revalidate_descriptors_and_keep_rounding() {
    check(
        r#"
    function read(n,a,s){for(let i=0;i<n;i++) s+=a[i&1].x;return s}
    let hits=0,p={get x(){return ++hits}},rows=[{x:1},{x:3}];
    let v=read(127,rows,0);rows[0]=Object.create(p);
    let w=read(128,rows,0);
    let holes=[,{x:-0}];Object.setPrototypeOf(holes,{0:{x:-0}});
    [v,w,hits,1/read(80,holes,-0),read(111,[{x:1},{x:1}],2**53),
    read(100,[{x:NaN},{x:1}],0)].join()"#,
        "253,2272,64,-Infinity,9007199254740992,NaN",
    );
}

#[test]
fn sliced_lengths_are_utf16_and_replacements_are_observed() {
    check(
        r#"
    function read(n,t){let s=0;for(let i=0;i<n;i++)s+=t.slice(i&3,-1).length;return s}
    let a=read(128,'A🚀xy'),hits=0;String.prototype.slice=function(){hits++;return 'z'};
    [a,read(128,'test'),hits].join()"#,
        "320,128,128",
    );
}

#[test]
fn parsed_locals_do_not_leak_identity_or_cached_properties() {
    check(
        r#"
    let keep,seen=new WeakSet,src='{"x":2}';
    function read(n,t){let s=0;for(let i=0;i<n;i++){
        let v=JSON.parse(t); if(i===0)keep=v;if(i===1)seen.add(v);
        if(i>1 && (seen.has(v)||v===keep||v.extra))throw 'identity';
        s+=v.x;v.x=i;v.extra=true
    }return s}
    let a=read(100,src),x=keep.x;JSON.parse=function(){return {x:7}};
    [a,x,read(100,src)].join()"#,
        "200,0,700",
    );
}

#[test]
fn array_length_redefinition_coerces_before_validation_and_commits_failed_lock() {
    check(
        r#"
    let a=[1,2,3],n=0;Object.defineProperty(a,1,{configurable:false});
    let ok=Reflect.defineProperty(a,'length',{value:{valueOf(){n++;return 0}},writable:false});
    let same=Reflect.defineProperty(a,'length',{value:2});
    [ok,n,a.length,same,Reflect.defineProperty(a,2,{value:4}),Reflect.set(a,'length',2),
    Reflect.defineProperty(a,'length',{enumerable:true})].join()"#,
        "false,2,2,true,false,false,false",
    );
}

#[test]
fn locale_string_reads_each_member_in_order_and_unwinds() {
    check(
        r#"
    let t=[{toLocaleString(){t[1]=7;throw 9}},1,null];
    try{t.toLocaleString()}catch(e){}
    t[0]={toLocaleString(){t[1]=8;return 'x'}}; t.push(t);
    t.toLocaleString()"#,
        "x,8,,",
    );
}

#[test]
fn json_length_matches_observed_escaping_and_inherited_hooks() {
    check(
        r#"
    function length(v){return JSON.stringify(v).length}
    let values=[-2147483648,0,9,10,100000,2147483647,'\0\n\b\x1f\ud834🌠\udc00','🎭'];
    let a={a:values,b:undefined}, encoded=JSON.stringify(a);
    if (length(a)!==encoded.length || !encoded.includes('\\u0000') ||
        !encoded.includes('\\ud834') || !encoded.includes('\\udc00')) throw 'escapes';
    let hits=0;Object.prototype.toJSON=function(){++hits;return 'xyz'};
    let n=length(a);delete Object.prototype.toJSON;
    let wide={a:0,b:0,c:1,d:2,e:3,f:4,g:5,h:6,i:7,toJSON(){++hits;return 123}};
    [n,length(wide),hits].join()"#,
        "5,3,2",
    );
}

#[test]
fn capture_reuse_never_rebinds_observable_environments() {
    check(
        r#"function run(){
      let refs=[], last;
      for(let i=0;i<220;i++){
        let f=(n=>()=>n+1)(i);
        if(i%11===0) refs.push(f);
        last=f;
      }
      let a=(n=>[()=>++n,()=>n])(5);
      let b=(n=>[()=>++n,()=>n])(20);
      return [refs.length,refs[0](),refs[19](),last(),a[0](),b[0](),a[1](),b[1]()]
    } run().join(',')"#,
        "20,1,210,220,6,21,6,21",
    );
}

#[test]
fn captured_with_scope_precedes_outer_local_but_not_inner_parameter() {
    check(
        r#"function create(){
      let x=6;
      with({x:9}){return [()=>x, x=>()=>x, v=>x=v]}
    }
    let fs=create(), g=fs[1](11); fs[2](13); [fs[0](),g()].join(',')"#,
        "13,11",
    );
}

#[test]
fn live_array_length_holes_and_sticky_exhaustion() {
    check(
        r#"let a=[1,2], s='';
        for (let item of a) { s+=item; if(item===1){a[1]=7;a.push(3)} }
        for (let item of a) { s+=item; a.length=0 }
        let it=a.values();it.next();a.push(9);
        let h=[,2];Array.prototype[0]=8;let [x,y]=h;delete Array.prototype[0];
        [s,it.next().done,x,y].join(',')"#,
        "1731,true,8,2",
    );
}

#[test]
fn live_array_close_uses_updated_return_and_saved_next() {
    check(
        r#"let a=[1,2,3], p=Object.getPrototypeOf(a.values()), s='';
        let next=p.next;
        for(let n of a){
          s+=n;
          if(n===1){ p.next=()=>({done:true}); p.return=function(){ s+=':'+next.call(this).value;return {} } }
          if(n===2)break;
        }
        p.next=next;delete p.return;s"#,
        "12:3",
    );
}

#[test]
fn destructuring_close_respects_abrupt_completion_and_reference_order() {
    check(
        r#"let s='', target={}, it={
      [Symbol.iterator](){return this},
      next(){s+='N';return {value:undefined}},
      return(){s+='R';return 1}
    };
    try{let [a]=it}catch(e){s+=e instanceof TypeError}
    function stop(){throw 'E'}
    try{let [a=stop()]=it}catch(e){s+=e}
    try{[...target[stop()]]=it}catch(e){s+=e}
    it.next=()=>{throw 'X'};
    try{let [a]=it}catch(e){s+=e}
    s"#,
        "NRtrueNREREX",
    );
}

#[test]
fn generator_return_closes_suspended_destructuring() {
    check(
        r#"let s='', it={
      [Symbol.iterator](){return this},
      next(){s+='N';return {}},
      return(){s+='R';return {}}
    };
    function* g(){[{}=yield]=it}
    function* h(){[...{}[yield]]=it}
    for(let f of [g,h]){let x=f();x.next();let value=x.return(5).value;s+=value}
    s"#,
        "NR5R5",
    );
}

#[test]
fn binding_read_preserves_receiver_accessors_and_prototype_changes() {
    check(
        r#"let count=0, proto={get x(){count++;return this.n}}, z=Object.create(proto);
      z.n=4;z.f=function(){return this.x};
      function make(v){return ()=>v.f()+v.x}
      let read=make(z), a=read();Object.defineProperty(z,'x',{value:9});
      [a,read(),count].join(',')"#,
        "8,18,2",
    );
}

#[test]
fn setter_and_template_optimizations_respect_descriptors_and_utf16() {
    check(
        r#"function f(z){
      let sum=0;for(let i=0;i<120;i++){z.v=i;sum+=z.x}return sum
    }
    let p={set v(i){this.x=i}},a=Object.create(p),b=Object.preventExtensions(Object.create(p));
    let first=f(a),second=f(b);Object.defineProperty(p,'x',{value:7});
    let t=0; for(let i=0;i<120;i++)t+=(`🌙先${i}`).length;
    [first,Number.isNaN(second), f(Object.create(p)), t, `${-0}`].join(',')"#,
        "7140,true,840,610,0",
    );
}

#[test]
fn continue_unwinds_only_the_crossed_iterator_and_finally_handlers() {
    check(
        r#"let s='', it={*[Symbol.iterator](){try {yield 1;yield 2} finally {s+='C'}}};
      outer:for(let n of [1,2]){
        for(let j of it){
          try{if(j===1)continue;continue outer}
          catch(e){s+='X'}
          finally{s+=j}
        }
      }
      try{throw 'Z'}catch(e){s+=e}s"#,
        "12C12CZ",
    );
}

#[test]
fn super_uses_lexical_constructor_and_binds_after_construction() {
    check(
        r#"let n=0;
      class A{constructor(){this.n=++n}}
      class B extends A{
        constructor(){
          let init=()=>()=>super();
          let made=init()();
          this.same=made===this;
          this.again=init();
        }
      }
      class C extends B{}
      let a=new C(),error=false;
      try{a.again()}catch(e){error=e instanceof ReferenceError}
      [a.n,n,a.same,error,a instanceof C].join(',')"#,
        "1,2,true,true,true",
    );
}

#[test]
fn for_head_allows_in_inside_destructuring_default() {
    check(
        r#"let a,b;
       for([a='length' in []] of [[]]){}
       for({b='x' in {x:1}} of [{}]){}
       a&&b"#,
        "true",
    );
}

#[test]
fn numeric_read_chains_preserve_source_order_coercion_and_zero() {
    check(
        r#"function f(items, lhs){
        let i=0,s=2;
        s+=(lhs-items[i])/(items[i+1]-items[i]);
        let z=1/(items[i]*items[i+2]);
        return [s,z];
      }
      let a=[2,4,-0];
      let x={valueOf(){a[1]=8;return 14}};
      [f(a,x), f([3,6,0],12)].join(',')"#,
        "4,-Infinity,5,Infinity",
    );
}

#[test]
fn division_and_bitwise_reductions_apply_to_int32_before_accumulating() {
    check(
        r#"function f(x,m){
      let a=0,b=0,c=0;for(let i=0;i<128;i++)a+=(i/x)|m;
      for(let i=0;i<128;i++)b+=(i/x)&m;
      for(let i=0;i<128;i++)c+=(i/x)^m;
      let values=Array.from({length:128},(_,i)=>i/x);
      return a===values.reduce((v,t)=>v+(t|m),0)&&
             b===values.reduce((v,t)=>v+(t&m),0)&&
             c===values.reduce((v,t)=>v+(t^m),0)
    }
    [0,-0,NaN,Infinity,-3.5,1e-15,9].every(x=>f(x,13)&&f(x,0))"#,
        "true",
    );
}

#[test]
fn json_plan_rebuilds_every_container_and_preserves_data_keys() {
    check(
        r#"let input='{"__proto__":{"n":1},"a":[{"x":-0},3],"v":1,"v":4}';
        let saved=JSON.parse(input);JSON.parse(input);JSON.parse(input);let b=JSON.parse(input);
        b.a[0].x=4;b.__proto__.n=9;
        let c=JSON.parse(input),d=JSON.parse(input);
        let e=JSON.parse(input.replace("3","5"));
        [b!==c,saved.a!==c.a,c.a[0]!==d.a[0],1/c.a[0].x,
         Object.hasOwn(c,'__proto__'),c.__proto__.n,c.v,e.a[1],
         JSON.parse(input,(k,v)=>k==="n"?7:v).__proto__.n].join()"#,
        "true,true,true,-Infinity,true,1,4,5,7",
    );
}

#[test]
fn repeated_regular_expressions_keep_separate_last_indices() {
    check(
        r#"function make(){return /a+/g} let a=make();a.test("aa");let b=make();
        [a!==b,a.lastIndex,b.lastIndex,b.test("a"),b.lastIndex,a.lastIndex].join()"#,
        "true,2,0,true,1,2",
    );
}

#[test]
fn optional_methods_keep_receivers_and_skip_all_arguments_on_miss() {
    check(
        r#"let i=0, o={x:4,add(a,b){return this.x+a+b}},args=[3,5];
        class A { add(x){return this.n+x} }
        class B extends A { test(){this.n=9;return super.add?.(...[5])} }
        [o?.add(...args),o.add?.(...args),(o?.add)?.(...args),(o?.add)(...args),
         o.none?.(++i),null?.[i++](++i),i,new B().test()].join()"#,
        "12,12,12,12,,,0,14",
    );
    for src in [
        "break",
        "continue",
        "missing: {break other}",
        "while(false){function f(){break}}",
    ] {
        let mut ctx = Context::new();
        assert!(ctx.eval(src).is_err(), "{src}");
    }
}

#[test]
fn search_and_copy_respect_sparsity_getters_and_read_order() {
    check(
        r#"let q=[],a={length:4294967295,get 1(){q.push(1);return 'x'},get 2(){throw 4}};
        let i=Array.prototype.indexOf.call(a,"x",1);
        let b=[1,2,3],n=b.includes(4,{valueOf(){b.push(4);return 0}});
        let other=Object.create({1:7});other.length=3;
        let c=[{toString(){c[1]="later";return "first"}},"old"];
        let d=[1,2];Object.defineProperty(d,"0",{get(){throw 5}});
        [i,q,n,c.join("|"),Array.prototype.indexOf.call(other,7),d.with(0,8).join(),d.toSpliced(0,1).join()].join("/")"#,
        "1/1/false/first|later/1/8,2/2",
    );
}

#[test]
fn entries_and_proxy_descriptors_keep_observable_steps() {
    check(
        r#"let closed=0;
        const input={[Symbol.iterator](){return {next(){return {value:2,done:false}},
          return(){closed++;return {done:true}}}}};
        try {Object.fromEntries(input)} catch(e) {}
        const p=new Proxy({x:1},{}); Object.defineProperty(p,"x",{value:2});
        let seen; const q=new Proxy({}, {defineProperty(t,k,d){seen=Object.keys(d);return true}});
        Object.defineProperty(q,"y",{value:4});
        function reject(target,keys){try {Reflect.ownKeys(new Proxy(target,{ownKeys(){return keys}}))}
          catch(e){return e instanceof TypeError} return false}
        let obj={get a(){delete this.b;return 1},b:2};
        [closed,Object.keys(p),p.x,seen,Object.values(obj),reject({},["x","x"]),
         reject(Object.preventExtensions({a:2}),[])].join("|")"#,
        "1|x|2|value|1|true|true",
    );
}

#[test]
fn record_replacement_and_callbacks_preserve_aliases_and_iterator_effects() {
    check(
        r#"function write(a,n){for(let i=0;i<n;i++)a[0]={x:i,y:i+1};return a[0]}
        let first={x:7,y:9},a=[first],last=write(a,10);
        let calls=0, rows=[{x:2},{get x(){calls++;return 4}},{x:1}];
        let k=2, needle={x:4};
        let found=rows.find(r=>r.x===needle.x),filtered=rows.filter(r=>r.x>=k),xs=rows.map(r=>r.x);
        let pair=[1];pair[Symbol.iterator]=function*(){yield 4};
        [first.x,first.y,last.x,last.y,found===rows[1],filtered.length,xs.join(),calls,
         [[1],pair].some(([x])=>x===needle.x)].join("|")"#,
        "7|9|9|10|true|2|2,4,1|3|true",
    );
}

#[test]
fn batched_numeric_rows_preserve_order_and_resume_at_observable_input() {
    check(
        r#"function plot(rows,dst){
            rows.forEach(([x,y],i)=>{dst.set([x*2+y,x-y*3,x**2-1,x/(y-2)],i*2)});
        }
        let rows=Array.from({length:18},(_,i)=>[i+1,2]),out=new Float32Array(38);
        let calls=0,saw;
        rows[10][Symbol.iterator]=function(){
            calls++;saw=out[18];rows[14]=[100,2];return [40,3].values()
        };
        plot(rows,out);
        [calls,saw,out[0],out[20],out[21],out[28],out[36],out[37]].join()"#,
        "1,22,4,83,31,202,323,Infinity",
    );
}

#[test]
fn numeric_field_stores_keep_alias_order_and_coercion() {
    check(
        r#"function assign(a,b,k){
            for(var i=0;i<41;i++){a.x=i*1.25;b.y=i-k;b.x=i+3}
        }
        let a={x:1,y:1},b={x:2,y:2};
        assign(a,a,9);let calls=0;
        let k={valueOf(){calls++;return 6}};
        assign(b,b,k);
        [a.x,a.y,b.x,b.y,calls].join()"#,
        "43,31,43,34,41",
    );
}

#[test]
fn closures_retain_each_block_entry() {
    check(
        r#"function run(n,x){
            let s=x, list=[];
            for(let i=0;i<n;i++){
                let c=i-x;
                list[i%9]=()=>c*.75;
                s+=list[(i*7)%9]?.()??1
            }
            return s
        }
        run(179,17)"#,
        "9329",
    );
    check(
        r#"function collect(){
            'use strict';
            let f=[],i=0;
            while(i<3){
                function get(){return x+y+shared}
                let x=i, y=i*10;
                var shared=i++;
                f.push(get)
            }
            return f.map(fn=>fn()).join()
        } collect()"#,
        "2,13,24",
    );
    check(
        r#"let f=[];
        for(const v of [1,2,3]){
            try{throw {n:v}}catch({n}){const c=n*2;f.push(()=>c+n)}
            for(const k=v;;){f.push(()=>k);break}
        }
        f.map(fn=>fn()).join()"#,
        "3,1,6,2,9,3",
    );
    check(
        r#"let out=[],f=[];
        for(let i=0;i<3;i++){
            let get=()=>x;
            try{get()}catch(e){out.push(e instanceof ReferenceError)}
            let x=i;
            f.push(get)
        }
        out.concat(f.map(g=>g())).join()"#,
        "true,true,true,0,1,2",
    );
}

#[test]
fn captured_reducer_cells_are_private_or_replaced() {
    check(
        r#"function sum(a,n) {
            let s=0;
            for(let i=0;i<n;i++){
                const d=i%4;
                s+=a.reduce((s,x)=>s+(x-d)*x,0)
            }
            return s
        }
        let saved=[], a=[1,2,3,4];
        a.reduce=function(fn,init) {
            saved.push(fn);
            if(saved.length===2)delete a.reduce;
            return Array.prototype.reduce.call(a,fn,init)
        };
        [sum(a,256),saved.length,saved[0](0,2),saved[1](0,2)].join()"#,
        "3840,2,4,2",
    );
}

#[test]
fn cached_json_scalar_arrays_have_independent_storage() {
    check(
        r#"let text='[[-0,2.25],["ok",true,null],[],[{"v":3}]]';
        for(let i=0;i<12;i++){
            let a=JSON.parse(text);
            a[0][0]=5;a[1].pop();a[2].push(1);a[3][0].v=7;
        }
        let b=JSON.parse(text);[1/b[0][0],b[0][1],b[1].length,b[2].length,b[3][0].v].join()"#,
        "-Infinity,2.25,3,0,3",
    );
}

#[test]
fn masked_array_writes_preserve_gaps_aliases_and_setters() {
    check(
        r#"function fill(a,n) {
            let b=a,s=0.25;
            for(let i=3;i<n;i++){a[i&5]=i;s+=b[i&5]}
            return s
        }
        let a=[0,1,2,3,4,5,6,7],s=fill(a,67),t=a.join();
        let count=0;
        Object.defineProperty(a,1,{set(x){count++},get(){return 1}});
        fill(a,67);
        [s,t,count].join()"#,
        "2208.25,66,65,2,3,62,63,6,7,16",
    );
}

#[test]
fn masked_typed_writes_observe_conversion_and_byte_offsets() {
    check(
        r#"function verify(T,base){
            let all=new T(36),a=all.subarray(2,34),s=.25;
            all[1]=42;all[34]=17;
            let n=base+1025;
            for(let i=base;i<n;i++){a[i&29]=i;s+=a[i&29]}
            let want=new T(32),one=new T(1),sum=.25;
            for(let k=base;k<n;k++){
                one[0]=k;want[k&29]=one[0];sum+=one[0]
            }
            return s===sum && a.join()===want.join() && all[1]===42 && all[34]===17
        }
        [[Int8Array,0],[Uint8Array,200],[Uint8ClampedArray,0],
         [Int16Array,32000],[Uint16Array,65000],[Float32Array,16777000],
         [Int32Array,17],[Uint32Array,8],[Float64Array,100]].every(pair=>verify(...pair))"#,
        "true",
    );
}

#[test]
fn computed_record_store_observes_descriptor_changes() {
    check(
        r#"function put(o,k,v){'use strict';o[k]=v}
        let o={a:0,7:0},trace=[],payload={n:6};
        put(o,"7",3);put(o,"a",4);
        let before=[o[7],o.a];
        Object.defineProperty(o,"a",{set(v){trace.push(this===o,v===payload)}});
        put(o,"a",payload);
        let p=new Proxy(o,{set(t,k,v){trace.push(k,v);return true}});
        put(p,"7",5);
        Object.defineProperty(o,"7",{writable:false});
        try{put(o,"7",9)}catch(e){trace.push(e instanceof TypeError)}
        let other=Object.create({set b(v){trace.push(this===other,v)}});
        put(other,"b",8);
        before.concat(trace,o[7]).join()"#,
        "3,4,true,true,7,5,true,true,8,3",
    );
}

#[test]
fn local_operand_stores_respect_aliases_and_conversion_hooks() {
    check(
        r#"function paint(a,b,n,x) {
            for(var i=1;i<n;i++){
                a.p=x-i;b.q=i/x;b.p=i+x;a.r=x%i
            }
        }
        let o={p:0,q:0,r:0},v={p:0,q:0,r:0};
        paint(o,o,65,2);
        let calls=0,x={valueOf(){calls++;return 2}};
        paint(v,v,65,x);
        [o.p,o.q,o.r,v.p,v.q,v.r,calls].join()"#,
        "66,32,2,66,32,2,256",
    );
}

#[test]
fn computed_offsets_preserve_coercion_and_lookup_order() {
    check(
        r#"function read(a,i,x) { let keys=a;let j=i;return keys[(j+x)%3] }
        let visits=0, gets=0, a=[10,20,30];
        Object.defineProperty(a,1,{get(){gets++;return 42}});
        let x={valueOf(){visits++;return 1}};
        a["-1"]=77;a["0.5"]=55;
        let p=new Proxy(a,{get(t,k){gets++;return t[k]}});
        [read(a,0,x),read(a,-2,1),read(a,.5,0),read(p,1,1),
         read(a,2147483647,1),visits,gets].join()"#,
        "42,77,55,30,30,1,2",
    );
}

#[test]
fn proxy_prototype_dispatch_retains_the_receiver_and_checks_fixed_targets() {
    check(
        r#"let calls=[],target={},handler={set(t,k,v,r){
            calls.push(this===handler,t===target,k,v,r===child);return true
        }};
        let child=Object.create(new Proxy(target,handler));
        child[1]=7;
        let fixed=Object.defineProperty({},'x',{value:-0});
        let proxy=new Proxy(fixed,{set(){return true}});
        calls.push(Reflect.set(proxy,'x',-0));
        try{proxy.x=0}catch(e){calls.push(e instanceof TypeError)}
        let locked=new Proxy({},{set(t,k){
            Object.defineProperty(t,k,{get(){return 4}});return true
        }});
        try{Reflect.set(locked,'z',8)}catch(e){calls.push(e instanceof TypeError)}
        calls.join()"#,
        "true,true,1,7,true,true,true,true",
    );
    check(
        r#"function C(){}
        let t={}, trace=[];
        let p=new Proxy(new Proxy(t,{getPrototypeOf(){return C.prototype}}),{});
        trace.push(p instanceof C,Object.getPrototypeOf(p)===C.prototype);
        Object.preventExtensions(t);
        try{trace.push(p instanceof C)}catch(e){trace.push(e instanceof TypeError)}
        trace.join()"#,
        "true,true,true",
    );
}

#[test]
fn transparent_proxies_preserve_receiver_through_long_chains() {
    check(
        r#"let p={},ob;
        let a=new Proxy({},{getPrototypeOf(){return p},set(t,k,v,r){ob=r;return true}});
        for(let i=0;i<512;i++)a=new Proxy(a,{});
        a.x=4;
        (ob===a && Object.getPrototypeOf(a)===p)"#,
        "true",
    );
}

#[test]
fn overwritten_closures_preserve_live_siblings_and_saved_functions() {
    check(
        r#"function run(){
            let slots=[],saved=[],siblings=[],total=0;
            for(let i=0;i<83;i++){
                let x=i;
                slots[i%3]=()=>++x;
                if(i%7===0)saved.push(slots[i%3]);
                if(i%9===0)siblings.push(()=>x);
                total+=slots[i%3]();
            }
            return [total,saved.map(f=>f()).join('-'),siblings.map(f=>f()).join('-')].join()
        }run()"#,
        "3486,2-9-16-23-30-37-44-51-58-65-72-79,2-10-19-28-37-46-55-65-73-82",
    );
}

#[test]
fn releasing_a_closure_binding_preserves_aliases_of_its_value() {
    check(
        r#"function run(){
            let ring=[],saved=[],first;
            for(let i=0;i<67;i++){
                let rec={id:i};
                ring[i%3]=()=>rec;
                if(i%11===0)saved.push(ring[i%3]());
                if(i===0)first=ring[0];
            }
            saved[0].id=101;
            return [first()===saved[0],saved.map(x=>x.id).join('-'),ring.map(f=>f().id).join('-')].join()
        }run()"#,
        "true,101-11-22-33-44-55-66,66-64-65",
    );
}

#[test]
fn private_method_names_keep_the_hash() {
    check(
        r#"class A {
            #x() {}
            static *#iterator() {}
            names() {return [this.#x.name, A.#iterator.name].join()}
        } new A().names()"#,
        "#x,#iterator",
    );
}

#[test]
fn nested_classes_capture_only_declared_private_names() {
    check(
        r#"class Outer {
            #x = 41;
            reader = class { #y = 1; get(o) { return o.#x + this.#y } };
            inner = class { get() { return this.#x } #x = 7 };
        }
        let o = new Outer();
        [new o.reader().get(o), new o.inner().get()].join()"#,
        "42,7",
    );
    check(
        r##"let result; with ({"#x": 123}) {
            class C { #x = 9; read(){return this.#x} }
            result = new C().read()
        } result"##,
        "9",
    );
    check(
        r##"globalThis["#missing"]=1;
        try { eval("class A { get(o) { return o.#missing; } }"); false }
        catch(e) {e instanceof SyntaxError}"##,
        "true",
    );
}

#[test]
fn eval_new_target_follows_lexical_function_context() {
    check(
        r#"let failures = 0;
        for (let code of ["new.target", "()=>new.target", "eval('new.target')", "(()=>eval('new.target'))()"]) {
            try { (0,eval)(code) } catch(e) { if(e instanceof SyntaxError) failures++ }
        }
        function C(){this.ok=(()=>eval("eval('new.target')"))()===C}
        [failures,new C().ok, (0,eval)("(function(){return new.target})()")===undefined].join()"#,
        "4,true,true",
    );
}

#[test]
fn projected_arrays_do_not_reuse_observable_storage() {
    check(
        r#"function run(){
            let rows=[{x:1},{x:3},{x:5}], saved=[], total=0;
            for(let i=0;i<60;i++){
                let k=i%6;
                let t=rows.filter(r=>r.x>k).map(r=>r.x);
                if(i%7===0)saved.push(t);
                if(i%5===0)t.custom=1;
                if(i%4===0)Object.freeze(t);
                total+=t.length;
            }
            return [total,saved.map(t=>t.join('')).join('-'),new Set(saved).size].join()
        }run()"#,
        "90,135-35-35-5-5--135-35-35,9",
    );
}

#[test]
fn projected_numeric_fields_fall_back_before_observable_access() {
    check(
        r#"function run(k){
            let rows=[{x:-0},{x:2}], reads=0;
            let v=rows.map(r=>r.x*k);
            let out=[Object.is(v[0],-0),v[1],rows.map(r=>r.x/k)[1],
                rows.map(r=>r.x%k)[1],rows.map(r=>r.x-k)[1]];
            rows.push({x:"1"},{get x(){reads++;k++;return 5}});
            out.push(rows.map(r=>r.x+k).join("-"),reads,k);
            return out.join();
        }run(4)"#,
        "true,8,0.5,2,-2,4-6-14-10,1,5",
    );
}

#[test]
fn repeated_indexed_fields_check_indices_and_replay_effectful_reads_once() {
    check(
        r#"function run(factor){
            let reads=0, rows=[{x:2,y:3},{x:5,y:7}], sum=0;
            for(let i=0;i<40;i++){
                sum+=rows[i%2].x*factor+rows[i%2].y;
                sum+=rows[i%2].x*3-rows[(i+1)%2].y;
                sum+=rows[i%2].x+rows[i%2].y;
            }
            let i=0;
            rows[0]={get x(){reads++;rows[0]={y:17};return 4},y:0};
            let a=rows[i].x*factor+rows[i].y;
            rows[0]={x:2,get y(){reads++;return 3}};
            return [sum,a,rows[i].x+rows[i].y,reads].join()
        }run(2)"#,
        "1040,25,5,2",
    );
}

#[test]
fn discarded_arrows_never_transfer_properties_or_receiver_state() {
    check(
        r#"function run(){
            let slots=[],saved=[],ok=true;
            for(let i=0;i<61;i++){
                let x=i;
                slots[i%3]=(i%2===0)?()=>x:(a)=>a+x;
                let f=slots[i%3];
                ok=ok && Object.getPrototypeOf(f)===Function.prototype
                    && !('extra' in f) && f.name==='' && f.length===i%2 && Object.isExtensible(f);
                if(i%10===0)saved.push(f);
                f.extra=i;
                Object.defineProperty(f,'name',{value:'previous'});
                Object.setPrototypeOf(f,null);
                if(i%4===0)Object.freeze(f);
            }
            return [ok,saved.every(f=>f()===f.extra && f.name==='previous' && Object.getPrototypeOf(f)===null)].join();
        }run()"#,
        "true,true",
    );
}

#[test]
fn callback_shell_recycling_keeps_escaped_results_and_shared_bindings() {
    check(
        r#"function run(){
            let saved=[],s=0,handlers=[],rows=[1,2];
            for(let i=0;i<32;i++){
                let v=i;
                saved.push([0].map(()=>()=>v)[0]);
                handlers.push(()=>v);
                s+=rows.map(x=>x+v)[0];
                v++;
            }
            let a=Reflect.apply(()=>()=>91,null,[]);
            return [s,saved[5](),handlers[5](),saved[31](),a()].join();
        }run()"#,
        "528,6,6,32,91",
    );
}

#[test]
fn native_methods_can_retain_or_return_the_callback() {
    check(
        r#"function run(){
            let a=[],b=[],seen=new Set();
            for(let i=0;i<35;i++){
                let x=i;
                a.push(()=>x);
                b.push([1].map(y=>y+x)[0]);
                seen.add(a[i]);
            }
            return [seen.size,a.every((f,k)=>f()===k && b[k]===k+1)].join();
        }run()"#,
        "35,true",
    );
}

#[test]
fn map_reads_after_writes_respect_aliases_overrides_and_different_keys() {
    check(
        r#"function run(x){
            let m=new Map(),other=new Map(),alias=m,total=0,calls=0;
            for(let i=0;i<40;i++){
                let k=i&3;
                m.set(k,{x:i+x});
                total+=alias.get(k).x;
                other.set(k,{x:1});
                m.set(k,{x:i+x});
                total+=other.get(k).x;
                if(i===19)m.get=function(k){calls++;return {x:2}};
            }
            return [total,calls].join()
        }run(1)"#,
        "290,20",
    );
}

#[test]
fn class_field_keys_are_evaluated_once_before_static_values() {
    check(
        r#"let log=[], types=[];
        function key(s){log.push(s);return {toString(){log.push(s+'!');return s}}}
        for(let i=0;i<2;i++){
            types.push(class Named {
                [key('a'+i)]=42;
                static [key('s'+i)]=Named.f();
                [key('b'+i)]=7;
                static f(){log.push('v');return 3}
            });
        }
        let A=types[0],B=types[1];
        [log.join('-'),new A().a0,new A().b0,new B().a1,A.s0,B.s1,log.length].join()"#,
        "a0-a0!-s0-s0!-b0-b0!-v-a1-a1!-s1-s1!-b1-b1!-v,42,7,42,3,3,14",
    );
    check(
        r#"let C=42;try {let T=class C {[C]=0};false} catch(e){e instanceof ReferenceError}"#,
        "true",
    );
}

#[test]
fn dense_search_preserves_guards_and_direction() {
    check(
        r#"function run(){
            let t=70, i=0, a=Array.from({length:100},(_,k)=>k);
            while(t>a[i+1])++i;
            let up=i;
            t=6;while(t<a[i])--i;
            let down=i;
            let b=[1,2,3,4,5],calls=0;
            Object.defineProperty(b,2,{get(){calls++;t=0;return 4}});
            i=0;t=5;while(t>b[i])++i;
            let j=0,c=[1,2,2,3];
            while(j<c[j])++j;
            return [up,down,i,calls,j].join()
        }run()"#,
        "69,6,3,1,2",
    );
}

#[test]
fn map_field_reads_recheck_entries_and_prototypes() {
    check(
        r#"function run(){
            let calls=0, m=new Map([[0,{v:1}],[1,{v:2}]]),s=0;
            for(let i=0;i<10;i++){
                if(i===2){m.delete(0);m.set(0,{v:4})}
                if(i===4)m.set(0,{get v(){calls++;return 8}});
                if(i===6)m.set(0,Object.create({v:16}));
                if(i===8)m.get=()=>({v:32});
                s+=m.get(i&1).v;
            }
            return [s,calls].join();
        }run()"#,
        "101,1",
    );
}

#[test]
fn static_initializers_receive_class_for_private_and_computed_keys() {
    check(
        r#"class Base { static get value(){return this.seed+3} }
        class C extends Base {
            static seed=10;
            static #saved=this;
            static ['sum']=this.seed+super.value;
            static #priv=()=>this;
            static ['fn']=function(){};
            static named=function other(){};
            static test(){return [this.#saved===this,this.sum,this.#priv.name,this.#priv()===this,this.fn.name,this.named.name]}
        }
        C.test().join()"#,
        "true,23,#priv,true,fn,other",
    );
}

#[test]
fn instance_fields_have_their_own_lexical_environment() {
    check(
        r#"let outer=7,ran=false;
        class A { get x(){return 6} }
        class B extends A {
          n=outer+super.x;
          target=()=>new.target;
          test=()=>eval("ran=true; arguments");
          f=function(){return arguments[0]};
          constructor(outer){super();this.param=outer}
        }
        let b=new B(50),rejected=false;
        try{b.test()}catch(e){rejected=e instanceof SyntaxError}
        [b.n,b.param,b.target()===undefined,b.f(8),ran,rejected].join()"#,
        "13,50,true,8,false,true",
    );
}

#[test]
fn typeof_arguments_is_still_forbidden_in_field_eval() {
    check(
        r#"let ran=false;
        class A { x = eval("ran=true; typeof arguments"); }
        try { new A(); false } catch(e) { e instanceof SyntaxError && !ran }"#,
        "true",
    );
}

#[test]
fn derived_intrinsics_retain_slots_and_use_the_requested_prototype() {
    check(
        r#"
        class N extends Number {}
        class B extends Boolean {}
        class S extends String {}
        class D extends Date {}
        class R extends RegExp {}
        class F extends Function {}
        class O extends Object {}
        class V extends DataView {}
        class P extends Promise {}
        class W extends WeakRef {}
        let a = {}, n=new N(12), b=new B(false), s=new S("ab"), d=new D(27),
            r=new R("a"), f=new F("return 3"), o=new O(a),
            v=new V(new ArrayBuffer(2)), p=new P(resolve=>resolve(1)), w=new W(a);
        n instanceof N && n.valueOf()===12 && b instanceof B && !b.valueOf()
            && s instanceof S && s[1]==="b" && d instanceof D && d.getTime()===27
            && r instanceof R && r.test("a") && f instanceof F && f()===3
            && o instanceof O && o!==a && new Object(a)===a
            && v instanceof V && v.byteLength===2 && p instanceof P
            && w instanceof W && w.deref()===a
    "#,
        "true",
    );
    check(
        r#"
        function Target() {}
        Target.prototype = 1;
        let fallback = Reflect.construct(Number, [4], Target);
        let log = "";
        let Trap = new Proxy(Target, {get(t, k) {
            if(k==="prototype"){log+="p"; throw 1}
            return t[k];
        }});
        try {Reflect.construct(Promise,[()=>{log+="e"}],Trap)}catch(e){}
        try {Reflect.construct(Number,[{valueOf(){log+="v";return 1}}],Trap)}catch(e){}
        try {Reflect.construct(RegExp,[{toString(){log+="s";return "a"}}],Trap)}catch(e){}
        try {new String(Symbol())}catch(e){log+="t"}
        (fallback instanceof Number)+":"+log
    "#,
        "true:pvppt",
    );
}

#[test]
fn collection_indexes_preserve_distinct_strings_and_live_order() {
    // Equal length and identical 32-bit UTF-16 hash, but distinct keys.
    check(
        r#"
        let a="1s7pe4m", b="0s6uloz", m=new Map(), s=new Set();
        m.set(a,1);m.set(b,2);s.add(a);s.add(b);
        let before=[m.size,m.get(a),m.get(b),s.size];
        m.delete(a);s.delete(b);
        before.concat([m.has(a),m.get(b),s.has(a),s.has(b)]).join(",")
    "#,
        "2,1,2,2,false,2,true,false",
    );
    check(
        r#"
        let m=new Map(), s=new Set();
        for(let i=0;i<128;i++){m.set(i,i+10);s.add(i)}
        let it=m.keys(), a=it.next().value;
        m.delete(-0); m.delete(1); m.set(1,81);m.set(-0,90);
        m.set(130,3);m.set(129,4);m.set(130,5);
        let b=it.next().value, n=m.size;
        s.delete(7);s.add(7);
        let v=[a,b,n,m.get(0),m.get(1),m.get(129),m.get(130),s.has(7),s.size];
        m.clear();m.set(0,8);m.set(1,9);
        v.concat([it.next().value,it.next().value,it.next().done,m.get(-0)]).join(",")
    "#,
        "0,2,130,90,81,4,5,true,128,0,1,true,8",
    );
    check(
        r#"
        let m=new Map(), t={};
        let keys=[0,NaN,-0,1.5,1,2,"2",t,NaN,2,4,0];
        for(let i=0;i<keys.length;i++)Map.prototype.set.call(m,keys[i],i);
        [m.size,m.get(0),m.get(-0),m.get(NaN),m.get(1.5),m.get(t),m.get("2"),m.get(2)].join(",")
    "#,
        "8,11,11,8,3,7,6,9",
    );
}

#[test]
fn computed_map_initializers_can_mutate_their_receiver() {
    check(
        r#"
        const m = new Map(), w=new WeakMap(), obj={};
        m.set(1,undefined);
        let calls=0;
        let hit=m.getOrInsertComputed(1,()=>++calls);
        let result=m.getOrInsertComputed(-0,k=>{
            if(1/k!==Infinity)throw 1;
            m.clear();m.set(k,5);m.set("later",3);return 6
        });
        let weak=w.getOrInsertComputed(obj,k=>{w.set(k,1);return 2});
        try{m.getOrInsertComputed(4,k=>{m.set(k,7);throw 8})}catch(e){}
        [hit===undefined,calls,result,m.get(0),m.size,m.get(4),weak,w.getOrInsert(obj,9),Set.prototype.keys===Set.prototype.values].join(",")
    "#,
        "true,0,6,6,3,7,2,2,true",
    );
}

#[test]
fn collection_consumers_observe_incremental_calls_and_close_on_error() {
    check(
        r#"
        let log = "";
        class C extends Map {
            get set(){ log+="s";return function(k,v){log+="a";throw 42} }
        }
        let input = {
            [Symbol.iterator](){log+="i";return this},
            next(){log+="n";return {done:false,value:[1,2]}},
            return(){log+="r";throw 3}
        };
        try {new C(input)} catch(e) {log+=e}
        log
    "#,
        "sinar42",
    );
    check(
        r#"
        const a=[1,2,3];
        const m=Map.groupBy(a,(v,i)=>{if(i===1)a.push(4);return v%2?NaN:-0});
        [m.size,m.get(NaN).join(""),m.get(0).join(""),Map[Symbol.species]===Map].join(",")
    "#,
        "2,13,24,true",
    );
    check(
        r#"
        let input=new Set([1,2,3]), trace="";
        let other={size:4,has(k){trace+=k;if(k===1){input.delete(2);input.add(4)}return true},keys(){}};
        input.isSubsetOf(other);
        let base=new Set([1,2,3]);
        let diff=base.difference({size:1,has(){},*keys(){base.clear();yield 2}});
        [trace,[...diff].join(""),base.size].join(",")
    "#,
        "134,13,0",
    );
}

#[test]
fn dense_collection_construction_falls_back_before_observable_reads() {
    check(
        r#"
        let calls=0, rows=[[1,1],[2,2],[3,3]];
        Object.defineProperty(rows[1],"1",{get(){calls++;rows[2][1]=9;return 42}});
        let m = new Map(rows);
        class Derived extends Map {
            get set(){Map.prototype.set.call(this,"seed",7);return Map.prototype.set}
        }
        let d=new Derived([[1,2],[1,3]]);
        let v=new Set([-0,+0,NaN,NaN]);
        [calls,m.get(2),m.get(3),d.get("seed"),d.get(1),d.size,v.size].join(",")
    "#,
        "1,42,9,7,3,2,2",
    );
}

#[test]
fn periodic_arithmetic_preserves_getter_effects_and_indexing() {
    check(
        r#"
        function run(n, o){
            let s=0;
            for(let i=0;i<n;i++){o.v+=i%9;s+=o.scaled}
            return s
        }
        let a={v:0,get scaled(){return this.v*.75}};
        let calls=0, b={v:0,get scaled(){calls++;return this.v*.75}};
        let x=run(179,a),y=run(179,b);
        [x===y,calls,a.v,b.v].join(",")
    "#,
        "true,179,712,712",
    );
    check(
        r#"
        function run(n){
            let o={v:0},s=0;
            for(let i=0;i<n;i++){o.v+=i%37;s+=o.v+i%5}
            return s
        }
        let x=run(907), total=0, last=0;
        for(let i=0;i<907;i++){last+=i-37*Math.floor(i/37);total+=last+i%5}
        x===total
    "#,
        "true",
    );
}

#[test]
fn projection_receivers_escape_through_callbacks_and_weak_handles() {
    check(
        r#"
        let held=[], weak, seen;
        let out=[{v:3},{v:4}].filter(o=>o.v>0).map((o,i,a)=>{
            if(i===0)held.push(a);
            return o.v
        });
        let result=[{v:9}].filter(o=>o.v>0).map((o,i,a)=>{
            weak=new WeakRef(a);return a
        });
        for(let i=0;i<40;i++){
            let a=[{v:7}].filter(o=>o.v>0).map(o=>o.v);
            let b=[].map(o=>o.v);
            b.push(99);
            seen=a[0]
        }
        [held[0][0].v,held[0].length,out.join(""),result[0]===weak.deref(),result[0][0].v,seen].join(",")
    "#,
        "3,2,34,true,9,7",
    );
    check(
        r#"
        let src, species=0;
        class A extends Array {
            static get [Symbol.species]() { species++;return class {constructor(){return src}} }
        }
        src=new A();
        let result=src.filter(()=>true);
        [result===src,species,result.length].join(",")
    "#,
        "true,1,0",
    );
}

#[test]
fn set_operations_observe_modified_iterator_prototypes() {
    check(
        r#"
        let a=new Set([1,2,3]), b=new Set([2,4]);
        let proto=Object.getPrototypeOf(b.keys()), original=proto.next;
        let reads=0, steps=0;
        Object.defineProperty(proto,"next",{configurable:true,get(){
            reads++;
            return function(){steps++;return original.call(this)}
        }});
        let u=a.union(b), d=a.difference(b), i=a.intersection(b), s=a.symmetricDifference(b);
        Object.defineProperty(proto,"next",{configurable:true,writable:true,value:original});
        [reads,steps,[...u].join(""),[...d].join(""),[...i].join(""),[...s].join("")].join(",")
    "#,
        "4,12,1234,13,2,134",
    );
    check(
        r#"
        let a=new Set([1,2,3]),b=new Set([1,2,3,4]);
        b.delete(1);b.add(1);b.delete(4);
        let u=a.union(b),s=b.symmetricDifference(b),d=b.difference(b);
        [u.size,s.size,d.size,[...b].join("")].join(",")
    "#,
        "3,0,0,231",
    );
}

#[test]
fn private_members_use_the_actual_receiver_and_shared_methods() {
    check(
        r#"
        class Parent { f(){return 8} }
        class A extends Parent {
            first=this.#f();
            #v=1;
            #f(){return super.f()+1}
            get #pair(){return this.#v}
            set #pair(n){this.#v=n}
            ref(){return this.#f}
            update(n){this.#pair=n;return this.#pair}
            static check(o){return #v in o && #pair in o && #f in o}
            static read(o){return o.#v}
            static write(o){o.#v=20}
            static #s(){return 1}
            static test(){return this.#s()}
        }
        class B extends A {}
        let a=new A(), b=new B(), p=new Proxy(a,{}), bad=0;
        try {A.read(p)} catch(e){if(e instanceof TypeError)bad++}
        try {A.write(p)} catch(e){if(e instanceof TypeError)bad++}
        try {B.test()} catch(e){if(e instanceof TypeError)bad++}
        let same=a.ref()===b.ref();
        Object.freeze(a);
        if(!Object.isFrozen(a)||Reflect.ownKeys(a).length!==1||Object.getOwnPropertyDescriptor(a,"first").writable)throw 1;
        [a.first,same,a.update(5),A.check(b),A.check(p),A.check(Object.create(a)),A.check(A.prototype),bad,A.test()].join(",")
    "#,
        "9,true,5,true,false,false,false,3,1",
    );
    check(
        r#"
        class Return { constructor(o){return o} }
        class Stamp extends Return {
            #v=4;
            static read(o){return o.#v}
            static write(o,v){o.#v=v}
        }
        let traps=0, raw={}, o=new Proxy(raw,{get(){traps++},set(){traps++},has(){traps++}});
        new Stamp(o); Stamp.write(o,6);
        let bad=0;
        try{new Stamp(o)}catch(e){if(e instanceof TypeError)bad++}
        try{Stamp.read(raw)}catch(e){if(e instanceof TypeError)bad++}
        [Stamp.read(o),traps,bad].join(",")
    "#,
        "6,0,2",
    );
}

#[test]
fn class_name_precedes_static_initialization_and_binding_uses_own_length() {
    check(
        r#"
        let A=class {static seen=this.name};
        let B; B=class {static seen=this.name};
        let D; D??=class {static seen=this.name};
        let E=class Named {static seen=this.name};
        let F=class {static name="custom"};
        let rejected=0;
        try{let C=class {static ["prototype"]=1}}catch(e){if(e instanceof TypeError)rejected++}
        try{let C=class {static {Object.preventExtensions(this)} static v=2}}catch(e){if(e instanceof TypeError)rejected++}
        [A.seen,B.seen,D.seen,E.seen,F.name,rejected].join(",")
    "#,
        "A,B,D,Named,custom,2",
    );
    check(
        r#"
        let calls=0,p={get length(){calls++;return 42}};
        function f(a,b){}
        Object.setPrototypeOf(f,p);
        delete f.length;
        let bound=Function.prototype.bind.call(f,null,1);
        [Object.getPrototypeOf(bound)===p,bound.length,calls].join(",")
    "#,
        "true,0,0",
    );
}

#[test]
fn bounded_scans_resume_before_observable_elements() {
    check(
        r#"
        function search(a,t) {
            let j=0;
            while(j<700 && t>=a[j])j++;
            return j
        }
        let a=[],reads=0;
        for(let i=0;i<700;i++)a.push(i);
        Object.defineProperty(a,700,{get(){throw 1}});
        let end=search(a,800);
        let b=a.slice(0,700);
        b[515]={valueOf(){reads++;return 999}};
        let mid=search(b,800);
        [end,mid,reads,search(a,258)].join(",")
    "#,
        "700,515,1,259",
    );
}

#[test]
fn derived_initializers_follow_each_successful_super_binding() {
    check(
        r#"
        let log="", probe;
        class A {constructor(n){log+="b";if(n<0)throw 1;this.n=n}}
        class B extends A {
            first=(log+="f",probe()===this);
            #n=this.n+1;
            constructor(n) {
                probe=()=>this;
                try {probe()}catch(e){if(e instanceof ReferenceError)log+="t"}
                if(n===0)return {};
                if(n===1){let call=()=>super(n);call()}
                else if(n===2){let obj=super(...[n]);if(obj!==this)throw 1}
                else {try{super(-1)}catch(e){super(n)}}
                try {super(n)}catch(e){if(e instanceof ReferenceError)log+="r"}
            }
            read(){return this.#n}
        }
        let a=new B(0),b=new B(1),c=new B(2),d=new B(3);
        [a.first,b.first,b.read(),c.read(),d.read(),log].join(",")
    "#,
        ",true,2,3,4,ttbfbrtbfbrtbbfbr",
    );
}

#[test]
fn enumeration_rechecks_keys_and_defers_proxy_operations() {
    check(
        r#"
        let p={x:1,z:2},o=Object.create(p),out=[];
        o.a=1;o.b=2;Object.defineProperty(o,'x',{value:3});
        for(let k in o){out.push(k);delete o.b}
        let count=0;
        for(let k in {'\ud800':0,'\ud801':1})count++;
        let proxy=new Proxy({a:1,b:2},{
            getOwnPropertyDescriptor(t,k){out.push('desc'+k);return Object.getOwnPropertyDescriptor(t,k)},
            getPrototypeOf(){out.push('proto');return null}
        });
        for(let k in proxy){out.push(k);break}
        let C;
        for(C=class {get ['x' in p](){return 42}};;)break;
        [out.join(':'),count,new C().true].join(',')
    "#,
        "a:z:desca:a,2,42",
    );
}

#[test]
fn numeric_leafs_read_live_captures_and_preserve_conversion_order() {
    check(
        r#"
        let base=4, scale=x=>base*x, delta=x=>x-base, saved=[];
        for(let i=0;i<12;i++){let n=i; saved[i%5]=()=>n*.75}
        let values=[scale(3),delta(3),saved[0](),saved[2]()];
        base=9;values.push(scale(2),delta(1));
        let reads=0;base={valueOf(){reads++;return 2}};
        values.push(scale(4),delta(5),reads);
        base=-0;values.push(Object.is(scale(5),-0));
        values.join(',')
    "#,
        "12,-1,7.5,5.25,18,-8,8,3,2,true",
    );
}

#[test]
fn enumeration_reads_live_plain_flags_and_terminal_prototypes() {
    check(
        r#"
        let tail=Object.create(null),child=Object.create(tail),out=[];
        child.a=1;child.b=2;tail.b=3;
        for(let k in child) {
            out.push(k);
            if(k==='a') {
                Object.defineProperty(child,'b',{enumerable:false});
                Object.defineProperty(tail,'last',{enumerable:true,get(){throw 1}});
            }
        }
        Object.defineProperty(Object.prototype,'visible',{enumerable:true,configurable:true,value:1});
        try {for(let k in {})out.push(k)}finally{delete Object.prototype.visible}
        out.join(',')
    "#,
        "a,last,visible",
    );
}

#[test]
fn counted_accessors_commit_before_observable_reads() {
    check(
        r#"
        let n=0,o={v:4,get x(){n++;return this.v*.5},get y(){n--;return this.v}};
        let a=[o.x,n,o.y,n];
        o.v={valueOf(){a.push(n);return 6}};
        a.push(o.x,n);
        Object.defineProperty(o,'v',{get(){throw n}});
        try{o.x}catch(e){a.push(e,n)}
        n=2147483647;
        try{o.x}catch(e){a.push(e,n)}
        a.join(',')
    "#,
        "2,1,4,0,1,3,1,2,2,2147483648,2147483648",
    );
}
