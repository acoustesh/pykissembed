// Lint files with one of pykissembed's canonical ESLint presets.
//
// Usage: node run.mjs <tsdoc|lint> <cwd>   (stdin: {"files": [...], "rules": {...}})
// Prints [{file, line, column, rule, message}] as JSON on stdout. The consumer's
// own ESLint config and inline `eslint-disable` comments are ignored on purpose:
// like `ruff --select=D`, the gate measures one fixed standard.
import { ESLint } from "eslint";
import js from "@eslint/js";
import jsdoc from "eslint-plugin-jsdoc";
import tsdoc from "eslint-plugin-tsdoc";
import stylistic from "@stylistic/eslint-plugin";
import tseslint from "typescript-eslint";

const [preset, cwd] = process.argv.slice(2);
const { files, rules } = JSON.parse(await new Response(process.stdin).text());

const ALL = ["**/*.{ts,tsx,mts,cts,js,jsx,mjs,cjs}"];
const JS = ["**/*.{js,jsx,mjs,cjs}"];
// TSDoc's standard tags, so jsdoc/check-tag-names accepts what tsdoc/syntax requires.
const TSDOC_TAGS = [
  "alpha", "beta", "decorator", "defaultValue", "eventProperty", "experimental",
  "inheritDoc", "internal", "label", "link", "packageDocumentation", "privateRemarks",
  "public", "readonly", "remarks", "sealed", "typeParam", "virtual",
];
const parser = {
  files: ALL,
  languageOptions: { parser: tseslint.parser, parserOptions: { ecmaFeatures: { jsx: true } } },
};

const PRESETS = {
  tsdoc: [
    parser,
    { ...jsdoc.configs["flat/recommended-tsdoc-error"], files: ALL },
    {
      files: ALL,
      plugins: { tsdoc },
      rules: {
        "tsdoc/syntax": "error",
        "jsdoc/check-tag-names": ["error", { definedTags: TSDOC_TAGS }],
        "jsdoc/require-jsdoc": ["error", {
          publicOnly: true,
          require: {
            ArrowFunctionExpression: true,
            ClassDeclaration: true,
            FunctionDeclaration: true,
            FunctionExpression: true,
            MethodDefinition: true,
          },
        }],
      },
    },
  ],
  lint: [
    parser,
    { ...js.configs.recommended, files: ALL },
    ...tseslint.configs.strictTypeChecked.map((c) => ({ ...c, files: ALL })),
    ...tseslint.configs.stylisticTypeChecked.map((c) => ({ ...c, files: ALL })),
    {
      ...stylistic.configs.customize({
        arrowParens: true, braceStyle: "1tbs", commaDangle: "always-multiline",
        indent: 2, jsx: true, quotes: "double", semi: true,
      }),
      files: ALL,
    },
    { files: ALL, languageOptions: { parserOptions: { projectService: true, tsconfigRootDir: cwd } } },
    { ...tseslint.configs.disableTypeChecked, files: JS },
  ],
};

const eslint = new ESLint({
  cwd,
  overrideConfigFile: true,
  overrideConfig: [...PRESETS[preset], { files: ALL, rules }],
  allowInlineConfig: false,
  errorOnUnmatchedPattern: false,
});
const out = [];
for (const result of await eslint.lintFiles(files)) {
  for (const m of result.messages) {
    out.push({
      file: result.filePath,
      line: m.line ?? 0,
      column: m.column ?? 0,
      // A null ruleId is a parse error: report it, never drop it.
      rule: m.ruleId ?? "parse-error",
      message: m.message,
    });
  }
}
process.stdout.write(JSON.stringify(out));
