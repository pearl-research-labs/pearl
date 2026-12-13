const baseConfig = require('./packages/eslint-config/index.js').default;

/** @type {import("eslint").Linter.Config[]} */
module.exports = [
  {
    ignores: [
      '**/node_modules/**',
      '**/.turbo/**',
      '**/dist/**',
      '**/dist-ssr/**',
      '**/out/**',
      '**/build/**',
      '**/bin/**',
      '**/signed-wallet/**',
      '**/generated/**',
      '**/.next/**',
      '**/next-env.d.ts',
      '**/stats.html',
      '**/tsconfig.tsbuildinfo',
      '**/electron.vite.config.*.mjs',
    ],
  },
  ...baseConfig,
];
