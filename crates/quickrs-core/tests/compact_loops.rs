//! Observable side effects and aliases must survive compact loop execution.
use quickrs_core::context::{Context, VmMode};

fn expect(src: &str, expected: &str) {
    for mode in [VmMode::Stack, VmMode::Hybrid, VmMode::Register] {
        let mut ctx = Context::new();
        ctx.set_vm_mode(mode);
        let result = ctx
            .eval(&format!("(function(n){{{src}}})(81)"))
            .unwrap_or_else(|err| panic!("{src} {}", ctx.format_exception(&err)));
        assert_eq!(ctx.to_rust_string(&result).unwrap(), expected, "{src}");
    }
}

#[test]
fn escaped_records_setters_and_global_bindings() {
    expect(
        "var o; for(var i=0;i<n;i++)var o={prev:o,id:i};return o.prev.prev.id",
        "78",
    );
    expect("var k=0; Object.defineProperty(Object.prototype,'z',{set(v){k+=v}}); for(var i=0;i<n;i++){var o={};o.z=i}return k", "3240");
    expect(
        "var k=0;var a={set x(x){k++},y:0};for(var i=0;i<n;i++){a.x=i;a.y=i}return k+a.y",
        "161",
    );
    expect("var k=0;Object.defineProperty(globalThis,'g',{get(){k++;return 1},set(v){k+=v}});for(var i=0;i<n;i++)g=g+1;return k","243");
    expect("var k=0;var a=new Proxy({x:0},{set(o,p,v){k+=v;return true}});for(var i=0;i<n;i++)a.x=i;return k","3240");
}

#[test]
fn mutable_call_targets_and_recursive_bindings() {
    expect("var o={v:0,add(x){this.v+=x;this.add=function(y){this.v-=y}}};for(var i=0;i<n;i++)o.add(1);return o.v","-79");
    expect(
        "function f(x){return x<2 ? x : f(x-1)+f(x-2)}var saved=f; f=()=>8;return saved(17)",
        "16",
    );
    expect(
        "function f(x){if(x<=0)return 2;return f(x-1)+f(x-3)}return f(5)",
        "18",
    );
    expect(
        "var v=1;function f(){v++}for(var i=0;i<n;i++)f();return v",
        "82",
    );
    expect(
        "const v=1;function f(){v++}try{for(var i=0;i<n;i++)f()}catch(e){return e.name}return v",
        "TypeError",
    );
}

#[test]
fn array_limits_aliasing_and_rounding() {
    expect("class A extends Array {push(x){return super.push(x*2)}}var a=new A();for(var i=0;i<n;i++){a.push(i);if(a.length>11)a.pop()}return a[10]","20");
    expect(
        "var a=new Uint8ClampedArray(8),s=0;for(var i=0;i<n;i++){a[i&7]=i+.5;s+=a[i&7]}return s",
        "3280",
    );
    expect("var a=new Float32Array(8),s=0;for(var i=0;i<n;i++){a[i&7]=i*0.1;s+=a[i&7]}return s===Array.from({length:n},(_,i)=>Math.fround(i*0.1)).reduce((x,y)=>x+y,0)","true");
    expect(
        "return [3,1,2,1,-0,0].sort((x,y)=>x-y).map(v=>1/v).slice(0,2).join()",
        "-Infinity,Infinity",
    );
    expect("return typeof Array.prototype.sort.call(true)", "object");
    expect(
        "try{Array.prototype.toSorted.call({length:2**32})}catch(e){return e.name}",
        "RangeError",
    );
}

#[test]
fn utf16_regex_state_and_exact_comparisons() {
    expect(
        r#"var s="";for(var i=0;i<n;i++){s+="\ud83d\ude00";if(s.length>8)s="x"}return s.length"#,
        "1",
    );
    expect("var t=0,re=/x/,s='x',k=0;re.lastIndex={valueOf(){k++;return 0}};for(var i=0;i<n;i++)if(re.exec(s))t++;return t+k", "162");
    expect(
        "var t=0,re=/x/g,s='x'; for(var i=0;i<n;i++)if(re.exec(s))t++;return t",
        "41",
    );
    expect(
        "var m=/(?<v>x)|(?<v>y)/d.exec('y');return m.groups.v+m.indices.groups.v.join()",
        "y0,1",
    );
    expect(
        "return [0n<'1.0',0n<'1e3','-3'<-1n,9007199254740992n<'9007199254740993'].join()",
        "false,false,true,true",
    );
}
