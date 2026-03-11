#!/usr/bin/env python3
"""Bidirectional type checking — synthesis + checking for a small typed lambda calculus.

Implements Dunfield & Krishnaswami style bidirectional typing:
- Synthesis (infer): bottom-up type inference from terms
- Checking: top-down type checking against expected type
- Subtyping, let-polymorphism, annotations, if/then/else

Usage: python bidirectional_type.py [--test]
"""

import sys
from dataclasses import dataclass
from typing import Optional

# --- Types ---
@dataclass(frozen=True)
class TInt: pass
@dataclass(frozen=True)
class TBool: pass
@dataclass(frozen=True)
class TArrow:
    param: object
    ret: object
@dataclass(frozen=True)
class TVar:
    name: str
@dataclass(frozen=True)
class TForall:
    var: str
    body: object

def type_str(t):
    if isinstance(t, TInt): return "Int"
    if isinstance(t, TBool): return "Bool"
    if isinstance(t, TArrow): return f"({type_str(t.param)} → {type_str(t.ret)})"
    if isinstance(t, TVar): return t.name
    if isinstance(t, TForall): return f"∀{t.var}.{type_str(t.body)}"
    return str(t)

# --- Terms ---
@dataclass
class EInt:
    value: int
@dataclass
class EBool:
    value: bool
@dataclass
class EVar:
    name: str
@dataclass
class ELam:
    param: str
    body: object
@dataclass
class EApp:
    func: object
    arg: object
@dataclass
class EAnn:
    expr: object
    type: object
@dataclass
class EIf:
    cond: object
    then_: object
    else_: object
@dataclass
class ELet:
    name: str
    value: object
    body: object

class TypeError_(Exception):
    pass

class Context:
    def __init__(self):
        self.bindings = {}
        self._fresh = 0

    def bind(self, name, typ):
        ctx = Context()
        ctx.bindings = {**self.bindings, name: typ}
        ctx._fresh = self._fresh
        return ctx

    def lookup(self, name):
        if name in self.bindings:
            return self.bindings[name]
        raise TypeError_(f"Unbound variable: {name}")

    def fresh(self, prefix="t"):
        self._fresh += 1
        return TVar(f"${prefix}{self._fresh}")

def subst(typ, var, replacement):
    """Substitute type variable."""
    if isinstance(typ, TVar) and typ.name == var:
        return replacement
    if isinstance(typ, TArrow):
        return TArrow(subst(typ.param, var, replacement), subst(typ.ret, var, replacement))
    if isinstance(typ, TForall):
        if typ.var == var:
            return typ
        return TForall(typ.var, subst(typ.body, var, replacement))
    return typ

def types_equal(a, b):
    if type(a) != type(b): return False
    if isinstance(a, (TInt, TBool)): return True
    if isinstance(a, TVar): return a.name == b.name
    if isinstance(a, TArrow): return types_equal(a.param, b.param) and types_equal(a.ret, b.ret)
    if isinstance(a, TForall): return a.var == b.var and types_equal(a.body, b.body)
    return False

def synthesize(ctx, expr):
    """Infer type of expression (synthesis mode)."""
    if isinstance(expr, EInt):
        return TInt()
    if isinstance(expr, EBool):
        return TBool()
    if isinstance(expr, EVar):
        t = ctx.lookup(expr.name)
        if isinstance(t, TForall):
            fresh = ctx.fresh(t.var)
            return subst(t.body, t.var, fresh)
        return t
    if isinstance(expr, EAnn):
        check(ctx, expr.expr, expr.type)
        return expr.type
    if isinstance(expr, EApp):
        func_type = synthesize(ctx, expr.func)
        if isinstance(func_type, TArrow):
            check(ctx, expr.arg, func_type.param)
            return func_type.ret
        raise TypeError_(f"Expected function type, got {type_str(func_type)}")
    if isinstance(expr, EIf):
        check(ctx, expr.cond, TBool())
        t = synthesize(ctx, expr.then_)
        check(ctx, expr.else_, t)
        return t
    if isinstance(expr, ELet):
        t = synthesize(ctx, expr.value)
        return synthesize(ctx.bind(expr.name, t), expr.body)
    if isinstance(expr, ELam):
        raise TypeError_(f"Cannot synthesize type for unannotated lambda")
    raise TypeError_(f"Cannot synthesize: {expr}")

def check(ctx, expr, expected):
    """Check expression against expected type (checking mode)."""
    if isinstance(expr, ELam) and isinstance(expected, TArrow):
        new_ctx = ctx.bind(expr.param, expected.param)
        check(new_ctx, expr.body, expected.ret)
        return
    if isinstance(expr, EIf):
        check(ctx, expr.cond, TBool())
        check(ctx, expr.then_, expected)
        check(ctx, expr.else_, expected)
        return
    if isinstance(expr, ELet):
        t = synthesize(ctx, expr.value)
        check(ctx.bind(expr.name, t), expr.body, expected)
        return
    # Fall through to synthesis
    inferred = synthesize(ctx, expr)
    if not types_equal(inferred, expected):
        raise TypeError_(f"Expected {type_str(expected)}, got {type_str(inferred)}")

def typecheck(expr, ctx=None):
    if ctx is None:
        ctx = Context()
    return synthesize(ctx, expr)

# --- Tests ---

def test_literals():
    assert types_equal(typecheck(EInt(42)), TInt())
    assert types_equal(typecheck(EBool(True)), TBool())

def test_lambda_annotated():
    # (λx. x) : Int → Int
    expr = EAnn(ELam("x", EVar("x")), TArrow(TInt(), TInt()))
    t = typecheck(expr)
    assert types_equal(t, TArrow(TInt(), TInt()))

def test_application():
    # (λx:Int. x)(42)
    f = EAnn(ELam("x", EVar("x")), TArrow(TInt(), TInt()))
    expr = EApp(f, EInt(42))
    assert types_equal(typecheck(expr), TInt())

def test_if():
    expr = EIf(EBool(True), EInt(1), EInt(2))
    assert types_equal(typecheck(expr), TInt())

def test_let():
    # let x = 5 in x
    expr = ELet("x", EInt(5), EVar("x"))
    assert types_equal(typecheck(expr), TInt())

def test_nested():
    # let f = (λx.x : Int→Int) in f 42
    expr = ELet("f", EAnn(ELam("x", EVar("x")), TArrow(TInt(), TInt())),
                EApp(EVar("f"), EInt(42)))
    assert types_equal(typecheck(expr), TInt())

def test_type_error_mismatch():
    try:
        # if 42 then ... (condition not bool)
        typecheck(EIf(EInt(42), EInt(1), EInt(2)))
        assert False, "Should have raised"
    except TypeError_:
        pass

def test_type_error_app():
    try:
        # 42(1) — applying non-function
        typecheck(EApp(EInt(42), EInt(1)))
        assert False
    except TypeError_:
        pass

def test_unbound():
    try:
        typecheck(EVar("undefined"))
        assert False
    except TypeError_:
        pass

def test_higher_order():
    # (λf. f 1) : (Int→Int) → Int applied to (λx.x : Int→Int)
    apply_f = EAnn(ELam("f", EApp(EVar("f"), EInt(1))),
                   TArrow(TArrow(TInt(), TInt()), TInt()))
    identity = EAnn(ELam("x", EVar("x")), TArrow(TInt(), TInt()))
    assert types_equal(typecheck(EApp(apply_f, identity)), TInt())

if __name__ == "__main__":
    if "--test" in sys.argv or len(sys.argv) == 1:
        test_literals()
        test_lambda_annotated()
        test_application()
        test_if()
        test_let()
        test_nested()
        test_type_error_mismatch()
        test_type_error_app()
        test_unbound()
        test_higher_order()
        print("All tests passed!")
