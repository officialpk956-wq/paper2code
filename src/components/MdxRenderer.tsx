import { MDXRemote } from 'next-mdx-remote/rsc';
import remarkMath from 'remark-math';
import remarkGfm from 'remark-gfm';
import rehypeKatex from 'rehype-katex';
import Link from 'next/link';
import React from 'react';
import { FadeIn } from './FadeIn';

function extractText(node: React.ReactNode): string {
  if (!node) return '';
  if (typeof node === 'string') return node;
  if (typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(extractText).join('');
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    return extractText(node.props.children);
  }
  return '';
}

function slugify(node: React.ReactNode): string {
  const text = extractText(node);
  return text
    .toLowerCase()
    .trim()
    .replace(/\s+/g, '-')
    .replace(/[^\w\-]+/g, '')
    .replace(/\-\-+/g, '-');
}

const customComponents = {
  h2: ({ children, ...props }: React.ComponentProps<'h2'>) => (
    <h2
      id={slugify(children)}
      className="text-[22px] md:text-[24px] font-semibold text-white mt-8 mb-4 border-b border-[#45413A] pb-2"
      {...props}
    >
      {children}
    </h2>
  ),
  h3: ({ children, ...props }: React.ComponentProps<'h3'>) => (
    <h3 className="text-[16px] font-semibold text-[#BDB7AE] mt-6 mb-2" {...props}>
      {children}
    </h3>
  ),
  p: ({ children, ...props }: React.ComponentProps<'p'>) => (
    <p className="text-base leading-[1.8] text-[#BDB7AE] mb-4" {...props}>
      {children}
    </p>
  ),
  ul: ({ children, ...props }: React.ComponentProps<'ul'>) => (
    <ul className="list-disc text-base text-[#BDB7AE] leading-[1.8] space-y-1.5 pl-5 mb-4" {...props}>
      {children}
    </ul>
  ),
  ol: ({ children, ...props }: React.ComponentProps<'ol'>) => (
    <ol className="list-decimal text-base text-[#BDB7AE] leading-[1.8] space-y-1.5 pl-5 mb-4" {...props}>
      {children}
    </ol>
  ),
  li: ({ children, ...props }: React.ComponentProps<'li'>) => (
    <li className="text-[#BDB7AE]" {...props}>
      {children}
    </li>
  ),
  code: ({ children, className, ...props }: React.ComponentProps<'code'>) => {
    const isInline = !className;
    if (isInline) {
      return (
        <code className="bg-[#2D2B28] px-1.5 py-0.5 rounded text-sm font-mono text-[#DC9674]" {...props}>
          {children}
        </code>
      );
    }
    return (
      <code className={className} {...props}>
        {children}
      </code>
    );
  },
  pre: ({ children, ...props }: React.ComponentProps<'pre'>) => (
    <pre className="architecture-source my-6" tabIndex={0} {...props}>
      {children}
    </pre>
  ),
  table: ({ children, ...props }: React.ComponentProps<'table'>) => (
    <div className="overflow-x-auto my-6 w-full">
      <table className="w-full border-collapse" {...props}>
        {children}
      </table>
    </div>
  ),
  th: ({ children, ...props }: React.ComponentProps<'th'>) => (
    <th className="bg-[#282622] text-white text-[12px] uppercase tracking-wider px-4 py-2 border-b border-[#45413A] text-left" {...props}>
      {children}
    </th>
  ),
  td: ({ children, ...props }: React.ComponentProps<'td'>) => (
    <td className="px-4 py-2 text-sm text-[#BDB7AE] border-b border-[#45413A]/50 text-left" {...props}>
      {children}
    </td>
  ),
  blockquote: ({ children, ...props }: React.ComponentProps<'blockquote'>) => (
    <blockquote className="pl-4 py-2 my-4 italic text-sm text-[#BDB7AE]" {...props}>
      {children}
    </blockquote>
  ),
  strong: ({ children, ...props }: React.ComponentProps<'strong'>) => (
    <strong className="text-white font-semibold" {...props}>
      {children}
    </strong>
  ),
  a: ({ children, href, ...props }: React.ComponentProps<'a'>) => {
    if (href && href.startsWith('/')) {
      return (
        <Link href={href} className="text-[#DC9674] hover:underline" {...props}>
          {children}
        </Link>
      );
    }
    return (
      <a href={href} className="text-[#DC9674] hover:underline" target="_blank" rel="noopener noreferrer" {...props}>
        {children}
      </a>
    );
  },
};

function preprocessAdmonitions(source: string): string {
  const lines = source.split('\n');
  const result: string[] = [];
  let inAdmonition = false;

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith(':::') && trimmed !== ':::') {
      inAdmonition = true;
      continue;
    } else if (trimmed === ':::') {
      inAdmonition = false;
      continue;
    }

    if (inAdmonition) {
      result.push('> ' + line);
    } else {
      result.push(line);
    }
  }

  return result.join('\n');
}

function splitMdxIntoSections(source: string): string[] {
  const lines = source.split('\n');
  const sections: string[][] = [[]];
  let inCodeBlock = false;

  for (const line of lines) {
    if (line.trim().startsWith('```')) {
      inCodeBlock = !inCodeBlock;
    }

    if (!inCodeBlock && line.startsWith('## ')) {
      sections.push([line]);
    } else {
      sections[sections.length - 1].push(line);
    }
  }

  return sections.map(sec => sec.join('\n')).filter(sec => sec.trim() !== '');
}

interface MdxRendererProps {
  source: string;
}

export default function MdxRenderer({ source }: MdxRendererProps) {
  const preprocessed = preprocessAdmonitions(source);
  const sections = splitMdxIntoSections(preprocessed);

  return (
    <div className="space-y-16">
      {sections.map((section, idx) => (
        <FadeIn key={idx}>
          <MDXRemote
            source={section}
            options={{
              mdxOptions: {
                remarkPlugins: [remarkMath, remarkGfm],
                rehypePlugins: [rehypeKatex],
              },
            }}
            components={customComponents}
          />
        </FadeIn>
      ))}
    </div>
  );
}
