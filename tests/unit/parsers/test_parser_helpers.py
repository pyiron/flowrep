import ast
import types
import unittest

from flowrep import base_models, edge_models, std
from flowrep.parsers import (
    constant_parser,
    parser_helpers,
    symbol_scope,
    workflow_parser,
)
from flowrep.prospective import atomic_recipe, helper_models

from flowrep_static import makers


class TestEnsureAllowed(unittest.TestCase):
    def test_with_class(self):
        class MyClass:
            pass

        with self.subTest("Rejects when type not included"):
            with self.assertRaises(TypeError) as ctx:
                parser_helpers._ensure_allowed(
                    MyClass, (types.FunctionType,), "@atomic"
                )
            self.assertIn("'@atomic' can only decorate 'function'", str(ctx.exception))
            self.assertIn("type", str(ctx.exception))

        with self.subTest("Accepts when type included"):
            parser_helpers._ensure_allowed(
                MyClass, (types.FunctionType, type), "@atomic"
            )

    def test_rejects_callable_instance(self):
        class Callable:
            def __call__(self):
                pass

        with self.assertRaises(TypeError) as ctx:
            parser_helpers._ensure_allowed(Callable(), (types.FunctionType,), "@atomic")
        self.assertIn("'@atomic' can only decorate 'function'", str(ctx.exception))
        self.assertIn("Callable", str(ctx.exception))

    def test_accepts_lambda(self):
        # Lambdas are FunctionType, so this should pass _ensure_function
        # (they fail later in parse_atomic due to source unavailability)
        f = lambda: None  # noqa: E731
        parser_helpers._ensure_allowed(f, (types.FunctionType,), "@atomic")

    def test_rejects_builtin(self):
        with self.assertRaises(TypeError) as ctx:
            parser_helpers._ensure_allowed(len, (types.FunctionType,), "@atomic")
        self.assertIn("'@atomic' can only decorate 'function'", str(ctx.exception))
        self.assertIn("builtin_function_or_method", str(ctx.exception))

    def test_custom_decorator_name(self):
        class Foo:
            pass

        with self.assertRaises(TypeError) as ctx:
            parser_helpers._ensure_allowed(Foo(), (types.FunctionType,), "@custom")
        self.assertIn("'@custom' can only decorate 'function'", str(ctx.exception))


class TestGetFunctionDefinition(unittest.TestCase):
    def test_valid_single_function(self):
        source = "def func(): pass"
        tree = ast.parse(source)
        func_def = parser_helpers.get_function_definition(tree)
        self.assertIsInstance(func_def, ast.FunctionDef)
        self.assertEqual(func_def.name, "func")

    def test_multiple_statements_raises_error(self):
        source = "def func1(): pass\ndef func2(): pass"
        tree = ast.parse(source)
        with self.assertRaises(ValueError):
            parser_helpers.get_function_definition(tree)

    def test_non_function_raises_error(self):
        source = "x = 1"
        tree = ast.parse(source)
        with self.assertRaises(ValueError):
            parser_helpers.get_function_definition(tree)


class TestGetSourceCode(unittest.TestCase):
    def test_returns_source_for_normal_function(self):
        def my_func():
            return 42

        source = parser_helpers.get_source_code(my_func)
        self.assertIn("def my_func", source)
        self.assertIn("return 42", source)

    def test_lambda_raises_error(self):
        func = lambda x: x * 2  # noqa: E731

        with self.assertRaises(ValueError) as ctx:
            parser_helpers.get_source_code(func)
        self.assertIn("lambda", str(ctx.exception))

    def test_dynamically_defined_function_raises_error(self):
        exec_globals = {}
        exec("def dynamic_func(x): return x", exec_globals)
        func = exec_globals["dynamic_func"]

        with self.assertRaises(ValueError) as ctx:
            parser_helpers.get_source_code(func)
        self.assertIn("source code unavailable", str(ctx.exception))

    def test_builtin_function_raises_error(self):
        with self.assertRaises(ValueError) as ctx:
            parser_helpers.get_source_code(len)
        self.assertIn("source code unavailable", str(ctx.exception))

    def test_dedents_source(self):
        # Nested function to ensure indentation exists
        def outer():
            def inner():
                return 1

            return inner

        func = outer()
        source = parser_helpers.get_source_code(func)
        # Should start at column 0, not be indented
        self.assertTrue(source.startswith("def inner"))


class TestGetAvailableSourceCode(unittest.TestCase):
    def test_returns_source_for_normal_function(self):
        def my_func():
            return 42

        source = parser_helpers.get_available_source_code(my_func)
        self.assertIsNotNone(source)
        self.assertIn("def my_func", source)

    def test_returns_none_for_lambda(self):
        result = parser_helpers.get_available_source_code(lambda: None)
        self.assertIsNone(result)

    def test_returns_none_for_dynamic_function(self):
        exec_globals = {}
        exec("def f(): pass", exec_globals)
        self.assertIsNone(parser_helpers.get_available_source_code(exec_globals["f"]))


class TestSignatureInfo(unittest.TestCase):
    def test_simple_params(self):
        def func(a, b, c):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.names, ["a", "b", "c"])
        self.assertEqual(info.have_defaults, [])
        self.assertEqual(info.have_restricted_kinds, {})

    def test_no_params(self):
        def func():
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.names, [])
        self.assertEqual(info.have_defaults, [])
        self.assertEqual(info.have_restricted_kinds, {})

    def test_all_defaults(self):
        def func(a=1, b="x", c=None):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.names, ["a", "b", "c"])
        self.assertEqual(info.have_defaults, ["a", "b", "c"])

    def test_mixed_defaults(self):
        def func(a, b, c=3, d="hello"):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.names, ["a", "b", "c", "d"])
        self.assertEqual(info.have_defaults, ["c", "d"])

    def test_keyword_only(self):
        def func(a, *, key):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.names, ["a", "key"])
        self.assertEqual(
            info.have_restricted_kinds,
            {"key": base_models.RestrictedParamKind.KEYWORD_ONLY},
        )

    def test_keyword_only_with_default(self):
        def func(a, *, key=42):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.have_defaults, ["key"])
        self.assertEqual(
            info.have_restricted_kinds,
            {"key": base_models.RestrictedParamKind.KEYWORD_ONLY},
        )

    def test_positional_only(self):
        def func(a, b, /, c):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.names, ["a", "b", "c"])
        self.assertEqual(
            info.have_restricted_kinds,
            {
                "a": base_models.RestrictedParamKind.POSITIONAL_ONLY,
                "b": base_models.RestrictedParamKind.POSITIONAL_ONLY,
            },
        )

    def test_varargs_included_in_names(self):
        """
        Note: this is a general purpose tool; variadics are intentionally rejected at
        a later stage.
        """

        def func(*args):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.names, ["args"])
        self.assertEqual(
            info.have_restricted_kinds,
            {"args": base_models.RestrictedParamKind.VAR_POSITIONAL},
        )

    def test_kwargs_included_in_names(self):
        """
        Note: this is a general purpose tool; variadics are intentionally rejected at
        a later stage.
        """

        def func(**kwargs):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(info.names, ["kwargs"])
        self.assertEqual(
            info.have_restricted_kinds,
            {"kwargs": base_models.RestrictedParamKind.VAR_KEYWORD},
        )

    def test_complex_signature(self):
        def func(pos_only, /, regular, *, kw_only, kw_with_default=True):
            pass

        info = parser_helpers.SignatureInfo.of(func)
        self.assertEqual(
            info.names, ["pos_only", "regular", "kw_only", "kw_with_default"]
        )
        self.assertEqual(info.have_defaults, ["kw_with_default"])
        self.assertEqual(
            info.have_restricted_kinds,
            {
                "pos_only": base_models.RestrictedParamKind.POSITIONAL_ONLY,
                "kw_only": base_models.RestrictedParamKind.KEYWORD_ONLY,
                "kw_with_default": base_models.RestrictedParamKind.KEYWORD_ONLY,
            },
        )


class TestGetAstFunctionNode(unittest.TestCase):
    def test_returns_function_def_node(self):
        def my_func(x, y):
            return x + y

        node = parser_helpers.get_ast_function_node(my_func)
        self.assertIsInstance(node, ast.FunctionDef)
        self.assertEqual(node.name, "my_func")
        self.assertEqual(len(node.args.args), 2)

    def test_lambda_raises_error(self):
        func = lambda: None  # noqa: E731

        with self.assertRaises(ValueError) as ctx:
            parser_helpers.get_ast_function_node(func)
        self.assertIn("lambda", str(ctx.exception))

    def test_dynamically_defined_function_raises_error(self):
        exec_globals = {}
        exec("def f(): pass", exec_globals)

        with self.assertRaises(ValueError) as ctx:
            parser_helpers.get_ast_function_node(exec_globals["f"])
        self.assertIn("source code unavailable", str(ctx.exception))


class TestResolveSymbolsToStrings(unittest.TestCase):
    def test_single_name(self):
        node = ast.Name(id="foo")
        result = parser_helpers.resolve_symbols_to_strings(node)
        self.assertEqual(result, ["foo"])

    def test_tuple_of_names(self):
        node = ast.Tuple(elts=[ast.Name(id="a"), ast.Name(id="b")])
        result = parser_helpers.resolve_symbols_to_strings(node)
        self.assertEqual(result, ["a", "b"])

    def test_non_name_raises(self):
        node = ast.Constant(value=42)
        with self.assertRaises(TypeError):
            parser_helpers.resolve_symbols_to_strings(node)


if __name__ == "__main__":
    unittest.main()


class TestConsumeCallArguments(unittest.TestCase):
    """Tests for consume_call_arguments function."""

    def _make_labeled_node(
        self, label: str, inputs: list[str], outputs: list[str] | None = None
    ) -> helper_models.LabeledRecipe:
        outputs = outputs or ["output_0"]
        return helper_models.LabeledRecipe(
            label=label,
            recipe=atomic_recipe.AtomicRecipe(
                reference=makers.make_reference(module="test.module", qualname="func"),
                inputs=inputs,
                outputs=outputs,
            ),
        )

    def _parse_call(self, call_str: str) -> ast.Call:
        return ast.parse(call_str, mode="eval").body

    def _make_scope(self, symbols: list[str]) -> symbol_scope.SymbolScope:
        return symbol_scope.SymbolScope(
            {s: edge_models.InputSource(port=s) for s in symbols}
        )

    def _consumed_pairs(self, scope: symbol_scope.SymbolScope) -> list[tuple[str, str]]:
        """Extract (symbol, consumer_port) pairs from scope consumptions."""
        return [(c.symbol, c.consumer_port) for c in scope._consumptions]

    def test_single_positional_arg(self):
        scope = self._make_scope(["x"])
        call = self._parse_call("func(x)")
        node = self._make_labeled_node("func_0", inputs=["a"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(self._consumed_pairs(scope), [("x", "a")])

    def test_multiple_positional_args(self):
        scope = self._make_scope(["x", "y", "z"])
        call = self._parse_call("func(x, y, z)")
        node = self._make_labeled_node("func_0", inputs=["a", "b", "c"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(
            self._consumed_pairs(scope), [("x", "a"), ("y", "b"), ("z", "c")]
        )

    def test_single_keyword_arg(self):
        scope = self._make_scope(["x"])
        call = self._parse_call("func(a=x)")
        node = self._make_labeled_node("func_0", inputs=["a"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(self._consumed_pairs(scope), [("x", "a")])

    def test_multiple_keyword_args(self):
        scope = self._make_scope(["x", "y"])
        call = self._parse_call("func(a=x, b=y)")
        node = self._make_labeled_node("func_0", inputs=["a", "b"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(self._consumed_pairs(scope), [("x", "a"), ("y", "b")])

    def test_mixed_positional_and_keyword(self):
        scope = self._make_scope(["x", "y"])
        call = self._parse_call("func(x, b=y)")
        node = self._make_labeled_node("func_0", inputs=["a", "b"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(self._consumed_pairs(scope), [("x", "a"), ("y", "b")])

    def test_keyword_args_out_of_order(self):
        scope = self._make_scope(["x", "y"])
        call = self._parse_call("func(b=y, a=x)")
        node = self._make_labeled_node("func_0", inputs=["a", "b"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        # Keywords consumed in call order, not definition order
        self.assertEqual(self._consumed_pairs(scope), [("y", "b"), ("x", "a")])

    def test_no_args(self):
        scope = self._make_scope([])
        call = self._parse_call("func()")
        node = self._make_labeled_node("func_0", inputs=[])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(self._consumed_pairs(scope), [])

    def test_literal_positional_injects_constant(self):
        """A JSON-compatible literal positional arg is no longer an error; it is
        injected as a ConstantRecipe source node and wired as a sibling edge."""
        scope = self._make_scope([])
        call = self._parse_call("func(42)")
        node = self._make_labeled_node("func_0", inputs=["a"])
        nodes: dict = {}

        parser_helpers.consume_call_arguments(scope, call, node, nodes)

        self.assertEqual(nodes["constant_0"].constant, 42)
        self.assertEqual(
            scope.edges[edge_models.TargetHandle(node="func_0", port="a")],
            edge_models.SourceHandle(node="constant_0", port="constant"),
        )

    def test_literal_keyword_injects_constant(self):
        scope = self._make_scope([])
        call = self._parse_call("func(a=42)")
        node = self._make_labeled_node("func_0", inputs=["a"])
        nodes: dict = {}

        parser_helpers.consume_call_arguments(scope, call, node, nodes)

        self.assertEqual(nodes["constant_0"].constant, 42)
        self.assertEqual(
            scope.edges[edge_models.TargetHandle(node="func_0", port="a")],
            edge_models.SourceHandle(node="constant_0", port="constant"),
        )

    def test_expression_positional_raises_type_error(self):
        scope = self._make_scope(["x", "y"])
        call = self._parse_call("func(x + y)")
        node = self._make_labeled_node("func_0", inputs=["a"])

        with self.assertRaises(TypeError) as ctx:
            parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertIn("symbolic input", str(ctx.exception))

    def test_nested_call_raises_type_error(self):
        scope = self._make_scope(["x"])
        call = self._parse_call("func(other_func(x))")
        node = self._make_labeled_node("func_0", inputs=["a"])

        with self.assertRaises(TypeError) as ctx:
            parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertIn("symbolic input", str(ctx.exception))

    def test_attribute_access_raises_type_error(self):
        scope = self._make_scope([])
        call = self._parse_call("func(obj.attr)")
        node = self._make_labeled_node("func_0", inputs=["a"])

        with self.assertRaises(TypeError) as ctx:
            parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertIn("symbolic input", str(ctx.exception))

    def test_subscript_raises_type_error(self):
        scope = self._make_scope([])
        call = self._parse_call("func(arr[0])")
        node = self._make_labeled_node("func_0", inputs=["a"])

        with self.assertRaises(TypeError) as ctx:
            parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertIn("symbolic input", str(ctx.exception))

    def test_string_literal_keyword_injects_constant(self):
        scope = self._make_scope([])
        call = self._parse_call("func(a='hello')")
        node = self._make_labeled_node("func_0", inputs=["a"])
        nodes: dict = {}

        parser_helpers.consume_call_arguments(scope, call, node, nodes)

        self.assertEqual(nodes["constant_0"].constant, "hello")

    def test_tuple_literal_raises_constant_parse_error(self):
        """A syntactic literal that ast.literal_eval accepts but is not
        JSON-compatible (e.g. a tuple) surfaces as a ConstantParseError, naming the
        consuming node/port."""
        scope = self._make_scope([])
        call = self._parse_call("func((1, 2))")
        node = self._make_labeled_node("func_0", inputs=["a"])

        with self.assertRaises(constant_parser.ConstantParseError) as ctx:
            parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertIn("func_0", str(ctx.exception))
        self.assertIn("a", str(ctx.exception))

    def test_partial_consumption_before_constant_injection(self):
        """Valid symbolic args are consumed alongside literal args injected as
        constants, in call order."""
        scope = self._make_scope(["x"])
        call = self._parse_call("func(x, 42)")
        node = self._make_labeled_node("func_0", inputs=["a", "b"])
        nodes: dict = {}

        parser_helpers.consume_call_arguments(scope, call, node, nodes)

        self.assertEqual(self._consumed_pairs(scope), [("x", "a"), ("constant_0", "b")])
        self.assertEqual(nodes["constant_0"].constant, 42)
        self.assertEqual(
            scope.edges[edge_models.TargetHandle(node="func_0", port="b")],
            edge_models.SourceHandle(node="constant_0", port="constant"),
        )

    def test_partial_consumption_before_error(self):
        """An earlier valid symbol arg is still consumed before a later
        genuinely-unparseable arg raises."""
        scope = self._make_scope(["x"])
        call = self._parse_call("func(x, other_func(y))")
        node = self._make_labeled_node("func_0", inputs=["a", "b"])

        with self.assertRaises(TypeError) as ctx:
            parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertIn("symbolic input", str(ctx.exception))
        self.assertEqual(self._consumed_pairs(scope), [("x", "a")])

    def test_preserves_underscore_names(self):
        scope = self._make_scope(["_private", "__dunder__"])
        call = self._parse_call("func(_private, __dunder__)")
        node = self._make_labeled_node("func_0", inputs=["a", "b"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(
            self._consumed_pairs(scope), [("_private", "a"), ("__dunder__", "b")]
        )

    def test_consumed_source_is_recorded(self):
        """Verify the full SymbolConsumption, not just the symbol/port pair."""
        scope = self._make_scope(["x"])
        call = self._parse_call("func(x)")
        node = self._make_labeled_node("func_0", inputs=["a"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        c = scope._consumptions[0]
        self.assertEqual(c.symbol, "x")
        self.assertEqual(c.consumer_node, "func_0")
        self.assertEqual(c.consumer_port, "a")
        self.assertEqual(c.source, edge_models.InputSource(port="x"))

    def test_generates_input_edges(self):
        """Consuming InputSource symbols produces correct input_edges."""
        scope = self._make_scope(["x", "y"])
        call = self._parse_call("func(x, b=y)")
        node = self._make_labeled_node("func_0", inputs=["a", "b"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(
            scope.input_edges,
            {
                edge_models.TargetHandle(
                    node="func_0", port="a"
                ): edge_models.InputSource(port="x"),
                edge_models.TargetHandle(
                    node="func_0", port="b"
                ): edge_models.InputSource(port="y"),
            },
        )

    def test_generates_sibling_edges(self):
        """Consuming SourceHandle symbols produces correct sibling edges."""
        scope = symbol_scope.SymbolScope(
            {"x": edge_models.SourceHandle(node="upstream_0", port="out")}
        )
        call = self._parse_call("func(x)")
        node = self._make_labeled_node("func_0", inputs=["a"])

        parser_helpers.consume_call_arguments(scope, call, node, {})

        self.assertEqual(scope.input_edges, {})
        self.assertEqual(
            scope.edges,
            {
                edge_models.TargetHandle(
                    node="func_0", port="a"
                ): edge_models.SourceHandle(node="upstream_0", port="out"),
            },
        )


class TestParserErrorMessagesIncludeSource(unittest.TestCase):
    def test_format_ast(self):
        expr = ast.parse("foo(x + 1)", mode="eval").body
        self.assertEqual(parser_helpers.format_ast(expr), "'foo(x + 1)'")
        self.assertEqual(parser_helpers.format_ast(None), "None")

    def test_resolve_symbols_to_strings_includes_unparsed_source(self):
        bad_node = ast.parse("foo(x)", mode="eval").body
        with self.assertRaises(TypeError) as ctx:
            parser_helpers.resolve_symbols_to_strings(bad_node)
        self.assertIn("'foo(x)'", str(ctx.exception))

        with self.assertRaises(TypeError) as ctx:
            parser_helpers.resolve_symbols_to_strings(None)
        self.assertIn("None", str(ctx.exception))

    def test_get_function_definition_includes_unparsed_source(self):
        tree = ast.parse("x = 1")
        with self.assertRaises(ValueError) as ctx:
            parser_helpers.get_function_definition(tree)
        self.assertIn("'x = 1'", str(ctx.exception))

    def test_consume_call_arguments_includes_unparsed_source(self):
        scope = symbol_scope.SymbolScope({"x": edge_models.InputSource(port="x")})
        call = ast.parse("func(x, other_func(y))", mode="eval").body
        assert isinstance(call, ast.Call)
        node = helper_models.LabeledRecipe(
            label="func_0",
            recipe=atomic_recipe.AtomicRecipe(
                reference=makers.make_reference(),
                inputs=["a", "b"],
                outputs=["out"],
            ),
        )
        with self.assertRaises(TypeError) as ctx:
            parser_helpers.consume_call_arguments(scope, call, node, {})
        self.assertIn("'other_func(y)'", str(ctx.exception))

    def test_workflow_parser_errors_include_unparsed_source(self):
        def bad_rhs(x):
            y = x + 1
            return y

        with self.assertRaises(ValueError) as ctx:
            workflow_parser.parse_workflow(bad_rhs)
        self.assertIn("'x + 1'", str(ctx.exception))

        def bad_condition(x):
            if x:  # noqa: SIM108
                y = std.identity(x)
            else:
                y = std.identity(x)
            return y

        with self.assertRaises(ValueError) as ctx:
            workflow_parser.parse_workflow(bad_condition)
        self.assertIn("'x'", str(ctx.exception))

        def bad_stmt(x):
            assert x
            y = std.identity(x)
            return y

        with self.assertRaises(TypeError) as ctx:
            workflow_parser.parse_workflow(bad_stmt)
        self.assertIn("'assert x'", str(ctx.exception))

        def bad_except(x):
            try:
                y = std.identity(x)
            except std.identity:
                y = std.identity(x)
            return y

        with self.assertRaises(ValueError) as ctx:
            workflow_parser.parse_workflow(bad_except)
        self.assertIn("'std.identity'", str(ctx.exception))
