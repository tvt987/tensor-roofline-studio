import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  PROJECT_DOCS,
  parseMarkdownDocument,
  type MarkdownBlock,
} from '../docs/projectDocsData';
import type { Locale } from '../i18n/translations';

export interface ProjectDocsDrawerProps {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly locale: Locale;
  readonly initialTabIndex?: 0 | 1 | 2 | 3;
}

const INLINE_TOKEN_RE = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*|\[[^\]]+\]\(https?:\/\/[^)\s]+\))/g;

function renderInlineMarkdown(text: string, keyPrefix: string): React.ReactNode[] {
  const parts: React.ReactNode[] = [];
  let lastIndex = 0;
  let tokenIdx = 0;

  for (const match of text.matchAll(INLINE_TOKEN_RE)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      parts.push(text.slice(lastIndex, idx));
    }
    const token = match[0];
    const k = `${keyPrefix}-${tokenIdx}`;
    tokenIdx += 1;

    if (token.startsWith('**') && token.endsWith('**')) {
      parts.push(
        <strong key={k} className="pdocs-strong">
          {token.slice(2, -2)}
        </strong>,
      );
    } else if (token.startsWith('`') && token.endsWith('`')) {
      parts.push(
        <code key={k} className="pdocs-inline-code">
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith('*') && token.endsWith('*')) {
      parts.push(
        <em key={k} className="pdocs-em">
          {token.slice(1, -1)}
        </em>,
      );
    } else if (token.startsWith('[')) {
      const linkMatch = token.match(/^\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)$/);
      if (linkMatch) {
        parts.push(
          <a
            key={k}
            href={linkMatch[2]}
            target="_blank"
            rel="noopener noreferrer"
            className="pdocs-link"
          >
            {linkMatch[1]}
          </a>,
        );
      } else {
        parts.push(token);
      }
    } else {
      parts.push(token);
    }
    lastIndex = idx + token.length;
  }

  if (lastIndex < text.length) {
    parts.push(text.slice(lastIndex));
  }
  return parts;
}

function renderMarkdownBlock(block: MarkdownBlock, idx: number): React.ReactNode {
  const key = `blk-${idx}`;
  switch (block.type) {
    case 'heading': {
      if (block.level === 1) {
        return (
          <h1 key={key} id={block.id} className="pdocs-h1">
            {renderInlineMarkdown(block.text, key)}
          </h1>
        );
      }
      if (block.level === 2) {
        return (
          <h2 key={key} id={block.id} className="pdocs-h2">
            {renderInlineMarkdown(block.text, key)}
          </h2>
        );
      }
      if (block.level === 3) {
        return (
          <h3 key={key} id={block.id} className="pdocs-h3">
            {renderInlineMarkdown(block.text, key)}
          </h3>
        );
      }
      return (
        <h4 key={key} id={block.id} className="pdocs-h4">
          {renderInlineMarkdown(block.text, key)}
        </h4>
      );
    }
    case 'paragraph':
      return (
        <p key={key} className="pdocs-p">
          {renderInlineMarkdown(block.text, key)}
        </p>
      );
    case 'hr':
      return <hr key={key} className="pdocs-hr" />;
    case 'blockquote':
      return (
        <blockquote key={key} className="pdocs-quote">
          {renderInlineMarkdown(block.text, key)}
        </blockquote>
      );
    case 'code':
      return (
        <div key={key} className="pdocs-code-wrap">
          <div className="pdocs-code-bar">
            <span>{block.lang.toUpperCase()}</span>
          </div>
          <pre className="pdocs-pre">
            <code>{block.code}</code>
          </pre>
        </div>
      );
    case 'list': {
      const ListTag = block.ordered ? 'ol' : 'ul';
      return (
        <ListTag key={key} className={block.ordered ? 'pdocs-ol' : 'pdocs-ul'}>
          {block.items.map((item, itemIdx) => (
            <li key={`${key}-li-${itemIdx}`} className="pdocs-li">
              {renderInlineMarkdown(item, `${key}-li-${itemIdx}`)}
            </li>
          ))}
        </ListTag>
      );
    }
    case 'table':
      return (
        <div key={key} className="pdocs-table-scroll">
          <table className="pdocs-table">
            <thead>
              <tr>
                {block.headers.map((head, cIdx) => (
                  <th
                    key={`${key}-th-${cIdx}`}
                    style={{ textAlign: block.alignments[cIdx] ?? 'left' }}
                  >
                    {renderInlineMarkdown(head, `${key}-th-${cIdx}`)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {block.rows.map((row, rIdx) => (
                <tr key={`${key}-tr-${rIdx}`}>
                  {row.map((cell, cIdx) => (
                    <td
                      key={`${key}-td-${rIdx}-${cIdx}`}
                      style={{ textAlign: block.alignments[cIdx] ?? 'left' }}
                    >
                      {renderInlineMarkdown(cell, `${key}-td-${rIdx}-${cIdx}`)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
  }
}

export const ProjectDocsDrawer: React.FC<ProjectDocsDrawerProps> = ({
  open,
  onClose,
  locale,
  initialTabIndex = 0,
}) => {
  const [activeTab, setActiveTab] = useState<number>(initialTabIndex);
  const [copied, setCopied] = useState<boolean>(false);
  const [activeSectionId, setActiveSectionId] = useState<string | null>(null);
  const contentRef = useRef<HTMLDivElement | null>(null);

  const activeDoc = PROJECT_DOCS[activeTab] ?? PROJECT_DOCS[0];
  const parsed = useMemo(() => parseMarkdownDocument(activeDoc.content), [activeDoc.content]);

  // Pause background WebGL stage at 0% GPU while Docs Drawer is open
  useEffect(() => {
    if (!open) return;
    window.dispatchEvent(new CustomEvent('tvt:pause-bg-webgl', { detail: { paused: true } }));
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    return () => {
      window.dispatchEvent(new CustomEvent('tvt:pause-bg-webgl', { detail: { paused: false } }));
      document.body.style.overflow = prevOverflow;
    };
  }, [open]);

  // Escape key closes drawer cleanly
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        ev.preventDefault();
        ev.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [open, onClose]);

  // Reset scroll to top on tab switch
  useEffect(() => {
    setCopied(false);
    setActiveSectionId(parsed.headings[0]?.id ?? null);
    if (contentRef.current) {
      contentRef.current.scrollTop = 0;
    }
  }, [activeTab, parsed.headings]);

  const handleCopyMarkdown = useCallback(async () => {
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(activeDoc.content);
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1800);
      }
    } catch {
      setCopied(false);
    }
  }, [activeDoc.content]);

  const handleJumpSection = useCallback((sectionId: string) => {
    setActiveSectionId(sectionId);
    const container = contentRef.current;
    if (!container) return;
    const target = container.querySelector<HTMLElement>(`#${CSS.escape(sectionId)}`);
    if (target) {
      target.scrollIntoView({ block: 'start' });
    }
  }, []);

  if (!open || typeof document === 'undefined') {
    return null;
  }

  const isVi = locale === 'vi';

  return createPortal(
    <div
      className="pdocs-backdrop"
      onClick={(ev) => {
        if (ev.target === ev.currentTarget) {
          onClose();
        }
      }}
      role="presentation"
    >
      <div
        data-testid="project-docs-drawer"
        className="pdocs-dialog"
        role="dialog"
        aria-modal="true"
        aria-label={isVi ? 'Tài liệu kỹ thuật Tensor Roofline Studio' : 'Tensor Roofline Studio Engineering Documentation'}
      >
        <header className="pdocs-header">
          <div className="pdocs-header-left">
            <span className="pdocs-badge">DOCS // v3.0</span>
            <div className="pdocs-title-block">
              <h2 className="pdocs-modal-title">
                {isVi ? 'Hồ Sơ Kỹ Thuật & Tài Liệu Dự Án' : 'Engineering Dossier & Tech Docs'}
              </h2>
              <span className="pdocs-file-meta">
                {activeDoc.filename} · {activeDoc.content.length.toLocaleString()} chars · WebGL Paused
              </span>
            </div>
          </div>

          <div className="pdocs-header-actions">
            <button
              type="button"
              data-testid="project-docs-copy-btn"
              onClick={handleCopyMarkdown}
              className={`pdocs-action-btn ${copied ? 'is-copied' : ''}`}
            >
              {copied
                ? isVi
                  ? 'Đã chép MD'
                  : 'Copied MD'
                : isVi
                  ? 'Chép Markdown'
                  : 'Copy Markdown'}
            </button>
            <button
              type="button"
              data-testid="project-docs-close-btn"
              onClick={onClose}
              className="pdocs-close-btn"
              aria-label={isVi ? 'Đóng tài liệu' : 'Close documentation'}
            >
              {isVi ? 'Đóng [ESC]' : 'Close [ESC]'}
            </button>
          </div>
        </header>

        <nav
          className="pdocs-tabs"
          role="tablist"
          aria-label={isVi ? '4 tài liệu độc lập của dự án' : '4 standalone project documentation chapters'}
        >
          {PROJECT_DOCS.map((doc) => {
            const isSelected = doc.index === activeTab;
            return (
              <button
                key={doc.id}
                type="button"
                role="tab"
                aria-selected={isSelected}
                data-testid={`project-docs-tab-${doc.index}`}
                onClick={() => setActiveTab(doc.index)}
                className={`pdocs-tab-btn ${isSelected ? 'active' : ''}`}
              >
                <span className="pdocs-tab-main">
                  {isVi ? doc.tabLabelVi : doc.tabLabelEn}
                </span>
                <span className="pdocs-tab-sub">
                  {isVi ? doc.tabLabelEn.slice(3) : doc.tabLabelVi.slice(3)}
                </span>
              </button>
            );
          })}
        </nav>

        <div className="pdocs-body-grid">
          <aside
            className="pdocs-toc scroll-contain"
            aria-label={isVi ? 'Chuyển nhanh mục lục' : 'Quick section jump'}
          >
            <div className="pdocs-toc-label">
              {isVi ? 'MỤC LỤC NHANH' : 'QUICK SECTION JUMP'}
            </div>
            <div className="pdocs-toc-list">
              {parsed.headings.map((h) => (
                <button
                  key={h.id}
                  type="button"
                  onClick={() => handleJumpSection(h.id)}
                  className={`pdocs-toc-item level-${h.level} ${activeSectionId === h.id ? 'active' : ''}`}
                >
                  {h.text.replace(/`/g, '')}
                </button>
              ))}
            </div>
          </aside>

          <article
            ref={contentRef}
            data-testid="project-docs-content"
            className="pdocs-article scroll-contain"
            tabIndex={0}
          >
            {parsed.blocks.map((block, idx) => renderMarkdownBlock(block, idx))}
          </article>
        </div>
      </div>
    </div>,
    document.body,
  );
};

export default ProjectDocsDrawer;
