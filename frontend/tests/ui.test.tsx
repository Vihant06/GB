import test from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { TopBar } from '../src/components/TopBar';
import { HomeSection } from '../src/components/HomeSection';
import { StreamingResponse, parseInline } from '../components/ui/streaming-response';
import {
  formatRepoHeaderCount,
  formatRepoHomeSummary,
  mergeRepoTarget,
  rememberRepoCounts,
  type RepoFileCounts,
} from '../src/lib/repoState';
import type { RepoTarget } from '../src/types/chat';

test('switching or creating chats preserves cached repository file counts instead of resetting to 0', () => {
  const cache: Record<string, RepoFileCounts> = {};
  const indexed: RepoTarget = {
    name: 'Vihant06/AttendenceManagement',
    url: 'https://github.com/Vihant06/AttendenceManagement',
    revision: 'a'.repeat(40),
    filesCount: 40,
    pythonFilesCount: 0,
    docsFilesCount: 1,
    indexed: true,
  };
  rememberRepoCounts(cache, indexed);

  const savedWithoutCount: RepoTarget = {
    name: 'Vihant06/AttendenceManagement',
    url: 'https://github.com/Vihant06/AttendenceManagement',
    revision: 'a'.repeat(40),
    indexed: true,
  };

  const merged = mergeRepoTarget(savedWithoutCount, indexed, cache);
  assert.ok(merged);
  assert.equal(merged.filesCount, 40);
  assert.equal(formatRepoHeaderCount(merged), '(40 files)');
  assert.equal(formatRepoHomeSummary(merged), '40 code files indexed · AST & RAG ready');

  const topBarHtml = renderToStaticMarkup(
    React.createElement(TopBar, {
      userName: 'Vihant',
      activeSection: 'Chat',
      hasMessages: true,
      activeRepo: merged,
      onNewChat: () => {},
    }),
  );
  assert.match(topBarHtml, /\(40 files\)/);
  assert.doesNotMatch(topBarHtml, /\(0 files\)/);

  const homeHtml = renderToStaticMarkup(
    React.createElement(HomeSection, {
      existingMessageCount: 0,
      activeRepo: merged,
      onIndexRepo: async () => indexed,
      onClearActiveRepo: () => {},
      onStartNewChat: () => {},
      onResumeChat: () => {},
    }),
  );
  assert.match(homeHtml, /\b40 code files indexed/);
  assert.doesNotMatch(homeHtml, /\b0 code files indexed/);
});

test('special tokenizer tokens <s>, </s>, and <unk> are preserved literally without HTML interpretation', () => {
  const sample = 'Tokenizer uses bos_token <s>, eos_token </s>, and unk_token <unk>.';
  const nodes = parseInline(sample, true);
  const codeTokens = nodes.filter((n) => n.type === 'code').map((n) => n.text);
  assert.deepEqual(codeTokens, ['<s>', '</s>', '<unk>']);

  const html = renderToStaticMarkup(
    React.createElement(StreamingResponse, { text: sample, status: 'done', actions: false }),
  );
  assert.match(html, /&lt;s&gt;/);
  assert.match(html, /&lt;\/s&gt;/);
  assert.match(html, /&lt;unk&gt;/);
});

test('leading and internal underscores remain literal during and after streaming', () => {
  const sample = 'Calls _evaluate_markers, __init__, and consume_value.';
  for (const final of [false, true]) {
    assert.deepEqual(parseInline(sample, final), [{ type: 'text', text: sample }]);
    assert.equal(parseInline('*emphasis*', final)[0].type, 'em');
  }
});
