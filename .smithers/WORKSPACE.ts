import { Smithers as S } from "@smthrs/targets";

/**
 * Smithers workspace declaration for SwarmLab.
 *
 * Keeps all Smithers caches under `.flows/` and excludes Python virtualenvs,
 * build caches, run receipts, and sidecar node_modules from workspace scans.
 */
export const Workspace = S.Workspace("swarmlab", {
  repository: "git+https://github.com/wakesync/swarmlab.git",
  cache: S.Cache({
    directory: ".flows",
    hostDirectories: [".build", ".runs", ".venv"],
  }),
  runtime: S.Runtime.Node({
    manifest: S.file("//.smithers/package.json"),
  }),
  packageManager: S.PackageManager.Pnpm({
    manifest: S.file("//.smithers/package.json"),
    lockfile: S.file("//.smithers/pnpm-lock.yaml"),
  }),
  nodeModules: S.Npm.NodeModules({
    packageJson: S.file("//.smithers/package.json"),
  }),
  host: S.Host({
    bins: ["uv", "python3"],
  }),
  discovery: {
    prune: [".venv", ".build", ".runs", ".flows", ".smithers/node_modules"],
  },
});
