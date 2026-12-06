import overviewDoc from '../../docs/01-project-overview.md?raw';
import userGuideDoc from '../../docs/02-user-guide.md?raw';
import techArchitectureDoc from '../../docs/03-tech-architecture.md?raw';
import engineeringSkillsDoc from '../../docs/04-engineering-skills.md?raw';

export interface ProjectDocEntry {
  readonly id: string;
  readonly index: 0 | 1 | 2 | 3;
  readonly filename: string;
  readonly stepCode: '01' | '02' | '03' | '04';
  readonly tabLabelVi: string;
  readonly tabLabelEn: string;
  readonly shortLabelVi: string;
  readonly shortLabelEn: string;
  readonly content: string;
}

export const PROJECT_DOCS: readonly ProjectDocEntry[] = [
  {
    id: 'project-overview',
    index: 0,
    filename: 'docs/01-project-overview.md',
    stepCode: '01',
    tabLabelVi: '01 Tổng Quan',
    tabLabelEn: '01 Overview',
    shortLabelVi: 'Tổng Quan Dự Án',
    shortLabelEn: 'Project Overview',
    content: overviewDoc.replace(/^\uFEFF/, ''),
  },
  {
    id: 'user-guide',
    index: 1,
    filename: 'docs/02-user-guide.md',
    stepCode: '02',
    tabLabelVi: '02 Hướng Dẫn',
    tabLabelEn: '02 User Guide',
    shortLabelVi: 'Hướng Dẫn Sử Dụng',
    shortLabelEn: 'User Guide',
    content: userGuideDoc.replace(/^\uFEFF/, ''),
  },
  {
    id: 'tech-architecture',
    index: 2,
    filename: 'docs/03-tech-architecture.md',
    stepCode: '03',
    tabLabelVi: '03 Công Nghệ',
    tabLabelEn: '03 Architecture',
    shortLabelVi: 'Công Nghệ Bên Trong',
    shortLabelEn: 'Tech Architecture',
    content: techArchitectureDoc.replace(/^\uFEFF/, ''),
  },
  {
    id: 'engineering-skills',
    index: 3,
    filename: 'docs/04-engineering-skills.md',
    stepCode: '04',
    tabLabelVi: '04 Kỹ Năng',
    tabLabelEn: '04 Skills',
    shortLabelVi: 'Kỹ Năng Kỹ Thuật',
    shortLabelEn: 'Engineering Skills',
    content: engineeringSkillsDoc.replace(/^\uFEFF/, ''),
  },
] as const;

export interface DocHeadingItem {
  readonly id: string;
  readonly level: 1 | 2 | 3 | 4;
  readonly text: string;
}

export type MarkdownBlock =
  | { readonly type: 'heading'; readonly level: 1 | 2 | 3 | 4; readonly id: string; readonly text: string }
  | { readonly type: 'paragraph'; readonly text: string }
  | { readonly type: 'code'; readonly lang: string; readonly code: string }
  | { readonly type: 'list'; readonly ordered: boolean; readonly items: readonly string[] }
  | { readonly type: 'table'; readonly headers: readonly string[]; readonly alignments: readonly ('left' | 'center' | 'right')[]; readonly rows: readonly (readonly string[])[] }
  | { readonly type: 'blockquote'; readonly text: string }
  | { readonly type: 'hr' };

export function slugifyHeading(text: string, seq: number): string {
  const ascii = text
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return `doc-sec-${seq}-${ascii || 'section'}`;
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((cell) => cell.trim());
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('|')) return false;
  const cells = splitTableRow(trimmed);
  return cells.length > 0 && cells.every((c) => /^:?-{3,}:?$/.test(c));
}

function parseTableAlignments(line: string): ('left' | 'center' | 'right')[] {
  return splitTableRow(line).map((cell) => {
    const starts = cell.startsWith(':');
    const ends = cell.endsWith(':');
    if (starts && ends) return 'center';
    if (ends) return 'right';
    return 'left';
  });
}

export function parseMarkdownDocument(raw: string): {
  readonly blocks: readonly MarkdownBlock[];
  readonly headings: readonly DocHeadingItem[];
} {
  const clean = raw.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n');
  const lines = clean.split('\n');
  const blocks: MarkdownBlock[] = [];
  const headings: DocHeadingItem[] = [];
  let i = 0;
  let headingSeq = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (trimmed === '') {
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^-{3,}$/.test(trimmed) || /^\*{3,}$/.test(trimmed)) {
      blocks.push({ type: 'hr' });
      i += 1;
      continue;
    }

    // Fenced code block
    const fenceMatch = trimmed.match(/^```([a-zA-Z0-9_-]*)$/);
    if (fenceMatch) {
      const lang = fenceMatch[1] || 'text';
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push({ type: 'code', lang, code: codeLines.join('\n') });
      continue;
    }

    // Heading (# .. ####)
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length as 1 | 2 | 3 | 4;
      const text = headingMatch[2].trim();
      headingSeq += 1;
      const id = slugifyHeading(text, headingSeq);
      blocks.push({ type: 'heading', level, id, text });
      if (level === 2 || level === 3) {
        headings.push({ id, level, text });
      }
      i += 1;
      continue;
    }

    // Pipe table
    if (trimmed.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(trimmed);
      const alignments = parseTableAlignments(lines[i + 1]);
      const rows: string[][] = [];
      i += 2;
      while (i < lines.length) {
        const rowTrimmed = lines[i].trim();
        if (!rowTrimmed || !rowTrimmed.includes('|')) break;
        rows.push(splitTableRow(rowTrimmed));
        i += 1;
      }
      blocks.push({ type: 'table', headers, alignments, rows });
      continue;
    }

    // Blockquote
    if (trimmed.startsWith('>')) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i += 1;
      }
      blocks.push({ type: 'blockquote', text: quoteLines.join(' ') });
      continue;
    }

    // Unordered list
    if (/^[-*]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length) {
        const t = lines[i].trim();
        if (/^[-*]\s+/.test(t)) {
          items.push(t.replace(/^[-*]\s+/, ''));
          i += 1;
        } else if (lines[i].startsWith('  ') && items.length > 0 && t !== '') {
          items[items.length - 1] = `${items[items.length - 1]} ${t}`;
          i += 1;
        } else {
          break;
        }
      }
      blocks.push({ type: 'list', ordered: false, items });
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length) {
        const t = lines[i].trim();
        if (/^\d+\.\s+/.test(t)) {
          items.push(t.replace(/^\d+\.\s+/, ''));
          i += 1;
        } else if (lines[i].startsWith('  ') && items.length > 0 && t !== '') {
          items[items.length - 1] = `${items[items.length - 1]} ${t}`;
          i += 1;
        } else {
          break;
        }
      }
      blocks.push({ type: 'list', ordered: true, items });
      continue;
    }

    // Paragraph
    const paraLines: string[] = [trimmed];
    i += 1;
    while (i < lines.length) {
      const next = lines[i].trim();
      if (
        next === '' ||
        next.startsWith('#') ||
        next.startsWith('```') ||
        next.startsWith('>') ||
        /^-{3,}$/.test(next) ||
        /^[-*]\s+/.test(next) ||
        /^\d+\.\s+/.test(next) ||
        (next.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
      ) {
        break;
      }
      paraLines.push(next);
      i += 1;
    }
    blocks.push({ type: 'paragraph', text: paraLines.join(' ') });
  }

  return { blocks, headings };
}
