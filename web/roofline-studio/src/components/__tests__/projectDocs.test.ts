import { describe, expect, it } from 'vitest';
import {
  PROJECT_DOCS,
  parseMarkdownDocument,
  slugifyHeading,
} from '../../docs/projectDocsData';

const EMOJI_RE = /\p{Extended_Pictographic}/u;
const DINGBAT_RE = /[\u2600-\u27BF]/;
const HTML_INJECTION_RE =
  /<\s*(?:script|iframe|object|embed|img|svg|style|link|meta|form)\b|on(?:error|load|click|mouseover)\s*=|javascript:/i;

describe('Wave 18 Project Documentation Dossier & Pure-React Parser', () => {
  it('loads all 4 separate standalone markdown documents with distinct rich content', () => {
    expect(PROJECT_DOCS).toHaveLength(4);
    expect(PROJECT_DOCS.map((d) => d.filename)).toEqual([
      'docs/01-project-overview.md',
      'docs/02-user-guide.md',
      'docs/03-tech-architecture.md',
      'docs/04-engineering-skills.md',
    ]);
    expect(PROJECT_DOCS.map((d) => d.index)).toEqual([0, 1, 2, 3]);

    const uniqueBodies = new Set(PROJECT_DOCS.map((d) => d.content.trim()));
    expect(uniqueBodies.size).toBe(4);

    for (const doc of PROJECT_DOCS) {
      expect(doc.content.trim().length, `${doc.filename} must be substantive`).toBeGreaterThan(3000);
      expect(doc.tabLabelVi.length).toBeGreaterThan(3);
      expect(doc.tabLabelEn.length).toBeGreaterThan(3);
    }
  });

  it('grounds every document factually in Tensor Roofline Studio v3.0 architecture and features', () => {
    const [overview, guide, arch, skills] = PROJECT_DOCS.map((d) => d.content);

    // 01 Project Overview
    expect(overview).toContain('B200_192');
    expect(overview).toContain('NVFP4');
    expect(overview).toContain('PagedAttention');
    expect(overview).toContain('DistServe');
    expect(overview).toContain('DEEPSEEK_R1_671B');
    expect(overview).toContain('livingRooflineActors.ts');

    // 02 User Guide
    expect(guide).toContain('Ridge 3D');
    expect(guide).toContain('Cutaway');
    expect(guide).toContain('naive-gemm');
    expect(guide).toContain('sram-tiling');
    expect(guide).toContain('fp8-tensor');
    expect(guide).toContain('ridge-lock');
    expect(guide).toContain('tvt:pause-bg-webgl');

    // 03 Tech Architecture
    expect(arch).toContain('19.1.0');
    expect(arch).toContain('0.176.0');
    expect(arch).toContain('0.115.12');
    expect(arch).toContain('StudioStageRuntime');
    expect(arch).toContain('fenceSync');
    expect(arch).toContain('0 PointLights');
    expect(arch).toContain('Content-Security-Policy');
    expect(arch).toContain('RooflineCanopyVolumetricFieldGLSL');

    // 04 Engineering Skills
    expect(skills).toContain('Solution Architect');
    expect(skills).toContain('Pollaczek-Khinchine');
    expect(skills).toContain('golden_vectors.json');
    expect(skills).toContain('ci-and-deploy.yml');
    expect(skills).toContain('Dockerfile');
  });

  it('enforces zero pictographic emojis, zero dingbats, and zero HTML injection tags across all 4 docs', () => {
    for (const doc of PROJECT_DOCS) {
      expect(EMOJI_RE.test(doc.content), `${doc.filename} must not contain emojis`).toBe(false);
      expect(DINGBAT_RE.test(doc.content), `${doc.filename} must not contain dingbats`).toBe(false);
      expect(EMOJI_RE.test(doc.tabLabelVi)).toBe(false);
      expect(EMOJI_RE.test(doc.tabLabelEn)).toBe(false);
      expect(
        HTML_INJECTION_RE.test(doc.content),
        `${doc.filename} must not contain raw HTML injection patterns`,
      ).toBe(false);
    }
  });

  it('parses headings, tables, lists, and code blocks cleanly for Quick Section Jump navigation', () => {
    for (const doc of PROJECT_DOCS) {
      const parsed = parseMarkdownDocument(doc.content);
      expect(parsed.blocks.length).toBeGreaterThan(10);
      expect(parsed.headings.length).toBeGreaterThanOrEqual(4);
      const hasH1 = parsed.blocks.some((b) => b.type === 'heading' && b.level === 1);
      const hasTable = parsed.blocks.some((b) => b.type === 'table');
      expect(hasH1, `${doc.filename} must start with H1`).toBe(true);
      expect(hasTable, `${doc.filename} must include structured tables`).toBe(true);
    }

    expect(slugifyHeading('1. Bài Toán Thực Tế / Domain', 1)).toBe('doc-sec-1-1-bai-toan-thuc-te-domain');
  });
});
