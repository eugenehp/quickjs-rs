//! Runs a small but realistic program through the engine.

use quickrs_core::context::Context;

const PROGRAM: &str = r#"
class Shape {
  constructor(name) { this.name = name; }
  area() { return 0; }
  toString() { return this.name + '(' + this.area().toFixed(2) + ')'; }
}

class Circle extends Shape {
  radius = 1;
  constructor(r) { super('Circle'); this.radius = r; }
  area() { return Math.PI * this.radius ** 2; }
}

class Rect extends Shape {
  constructor(w, h) { super('Rect'); this.w = w; this.h = h; }
  area() { return this.w * this.h; }
}

const shapes = [new Circle(2), new Rect(3, 4), new Circle(1)];

const byArea = shapes.slice().sort((a, b) => a.area() - b.area());
const total = shapes.reduce((sum, s) => sum + s.area(), 0);

const counts = new Map();
for (const s of shapes) {
  counts.set(s.name, (counts.get(s.name) || 0) + 1);
}

const report = {
  sorted: byArea.map(String),
  total: Number(total.toFixed(3)),
  counts: Object.fromEntries(counts),
  biggest: byArea.at(-1).name,
};

JSON.stringify(report, null, 2);
"#;

fn main() {
    let mut ctx = Context::new();
    match ctx.eval(PROGRAM) {
        Ok(v) => println!("{}", ctx.to_rust_string(&v).unwrap()),
        Err(e) => println!("uncaught: {}", ctx.format_exception(&e)),
    }
}
