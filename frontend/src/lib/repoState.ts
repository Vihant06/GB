import type { RepoTarget } from '../types/chat';

export type RepoFileCounts = Pick<RepoTarget, 'filesCount' | 'pythonFilesCount' | 'docsFilesCount'>;

export function repoCacheKey(repo: Pick<RepoTarget, 'name' | 'url'>): string {
  return (repo.url || repo.name).trim().toLowerCase().replace(/\/+$/, '');
}

export function rememberRepoCounts(
  cache: Record<string, RepoFileCounts>,
  repo?: RepoTarget | null,
): void {
  if (!repo) return;
  const count = repo.filesCount || repo.pythonFilesCount || 0;
  if (count <= 0) return;
  cache[repoCacheKey(repo)] = {
    filesCount: repo.filesCount,
    pythonFilesCount: repo.pythonFilesCount,
    docsFilesCount: repo.docsFilesCount,
  };
}

export function mergeRepoTarget(
  next: RepoTarget | null | undefined,
  current: RepoTarget | null | undefined,
  cache: Record<string, RepoFileCounts>,
): RepoTarget | null {
  if (!next) return null;
  const key = repoCacheKey(next);
  const sameAsCurrent = current && repoCacheKey(current) === key ? current : undefined;
  const cached = cache[key];
  const filesCount = next.filesCount || sameAsCurrent?.filesCount || cached?.filesCount;
  const pythonFilesCount = next.pythonFilesCount || sameAsCurrent?.pythonFilesCount || cached?.pythonFilesCount;
  const docsFilesCount = next.docsFilesCount || sameAsCurrent?.docsFilesCount || cached?.docsFilesCount;
  return {
    ...next,
    ...(filesCount ? { filesCount } : {}),
    ...(pythonFilesCount ? { pythonFilesCount } : {}),
    ...(docsFilesCount ? { docsFilesCount } : {}),
  };
}

export function formatRepoHeaderCount(repo: RepoTarget): string | null {
  const count = repo.filesCount || repo.pythonFilesCount || 0;
  return count > 0 ? `(${count} files)` : null;
}

export function formatRepoHomeSummary(repo: RepoTarget): string {
  if (repo.pythonFilesCount && repo.pythonFilesCount > 0) {
    return `${repo.pythonFilesCount} Python files indexed · AST & RAG ready`;
  }
  if (repo.filesCount && repo.filesCount > 0) {
    return `${repo.filesCount} code files indexed · AST & RAG ready`;
  }
  return 'Repository linked · AST & RAG ready';
}
