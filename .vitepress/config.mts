import { defineConfig } from 'vitepress'
import {
  readingNotesSidebar,
  foundationsCVSidebar,
  polygonMeshProcessingSidebar,
} from './readingnotes.mts'
import { courseNotesSidebar } from './coursenotes.mts'

export default defineConfig({
  base: '/',
  lang: 'en-US',
  title: 'Tiber Blog',
  description: 'AI Engineer - Computer Vision & Deep Learning',
  lastUpdated: true,
  cleanUrls: true,
  srcExclude: ['readingnotes/**/_source/**', 'private/**'],
  markdown: {
    math: true,
    config(md) {
      // Fallback for standard LaTeX delimiters \(...\) and \[...\] alongside $/$$
      md.inline.ruler.before('escape', 'math_inline_paren', (state, silent) => {
        if (state.src.slice(state.pos, state.pos + 2) !== '\\(') return false
        const start = state.pos + 2
        let match = start
        while ((match = state.src.indexOf(')', match)) !== -1) {
          let pos = match - 1
          while (pos >= start && state.src[pos] === '\\') pos -= 1
          if ((match - pos - 1) % 2 === 1) break
          match += 1
        }
        if (match === -1 || match - 1 <= start) return false
        if (!silent) {
          const token = state.push('math_inline', 'math', 0)
          token.markup = '\\('
          token.content = state.src.slice(start, match - 1)
        }
        state.pos = match + 1
        return true
      })

      md.block.ruler.after(
        'blockquote',
        'math_block_bracket',
        (state, start, end, silent) => {
          let pos = state.bMarks[start] + state.tShift[start]
          let max = state.eMarks[start]
          if (pos + 2 > max || state.src.slice(pos, pos + 2) !== '\\[') {
            return false
          }
          pos += 2
          const findClosingBracket = (lineText: string): number => {
            const trimmed = lineText.trimEnd()
            if (!trimmed.endsWith('\\]')) return -1
            const idx = trimmed.length - 2
            let bs = 0
            for (let i = idx; i >= 0 && trimmed[i] === '\\'; i -= 1) bs += 1
            return bs % 2 === 1 ? idx : -1
          }
          let firstLine = state.src.slice(pos, max)
          let found = false
          let lastLine = ''
          let next = start
          const firstClose = findClosingBracket(firstLine)
          if (firstClose !== -1) {
            firstLine = firstLine.slice(0, firstClose)
            found = true
          }
          while (!found) {
            next += 1
            if (next >= end) break
            pos = state.bMarks[next] + state.tShift[next]
            max = state.eMarks[next]
            if (pos < max && state.tShift[next] < state.blkIndent) break
            const closeIdx = findClosingBracket(state.src.slice(pos, max))
            if (closeIdx !== -1) {
              lastLine = state.src.slice(pos, pos + closeIdx)
              found = true
            }
          }
          if (!found) return false
          if (silent) return true
          state.line = next + 1
          const token = state.push('math_block', 'math', 0)
          token.block = true
          token.content =
            (firstLine && firstLine.trim() ? firstLine + '\n' : '') +
            state.getLines(start + 1, next, state.tShift[start], true) +
            (lastLine && lastLine.trim() ? lastLine : '')
          token.map = [start, state.line]
          token.markup = '\\['
          return true
        },
        { alt: ['paragraph', 'reference', 'blockquote', 'list'] }
      )
    },
  },
  head: [
    ['meta', { name: 'theme-color', content: '#6366f1' }],
    ['meta', { name: 'og:type', content: 'website' }],
    ['meta', { name: 'og:locale', content: 'en-US' }],
  ],
  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'Tiber Blog',
    nav: [
      { text: 'Home', link: '/' },
      { text: 'Paper Notes', link: '/notes/' },
      { text: 'Reading Notes', link: '/readingnotes/' },
      { text: 'Course Notes', link: '/coursenotes/' },
      { text: 'Projects', link: '/projects/' },
      { text: 'Resume', link: '/resume/' },
    ],
    sidebar: {
      '/readingnotes/foundations-of-computer-vision/': foundationsCVSidebar,
      '/readingnotes/polygon-mesh-processing/': polygonMeshProcessingSidebar,
      '/readingnotes/': readingNotesSidebar,
      '/coursenotes/': courseNotesSidebar,
      '/notes/': [
        {
          text: 'Paper Notes',
          items: [
            { text: 'Overview', link: '/notes/' },
            { text: 'Tags Index', link: '/notes/tags' },
          ]
        },
        {
          text: 'Object Detection',
          collapsed: false,
          items: [
            { text: 'YOLO Series', link: '/notes/detection/yolo' },
          ]
        },
        {
          text: 'Image Segmentation',
          collapsed: false,
          items: [
            { text: 'SAM Series', link: '/notes/segmentation/sam' },
          ]
        },
        {
          text: 'Transformer',
          collapsed: false,
          items: [
            { text: 'Vision Transformer', link: '/notes/transformer/vit' },
          ]
        },
      ],
      '/projects/': [
        {
          text: 'Projects',
          items: [
            { text: 'Overview', link: '/projects/' },
            { text: 'Real-time Detection', link: '/projects/detection' },
            { text: '3D Demo', link: '/projects/3d-demo' },
          ]
        },
      ],
      '/resume/': [
        {
          text: 'Resume',
          items: [
            { text: 'Chinese Resume', link: '/resume/' },
            { text: 'English Resume', link: '/resume/en' },
          ]
        },
      ],
    },
    socialLinks: [
      { icon: 'github', link: 'https://github.com/tiber2013' }
    ],
    footer: {
      message: 'Built with VitePress',
      copyright: 'Copyright © 2024-present Tiber'
    },
    search: {
      provider: 'local'
    },
    outline: {
      level: [2, 3]
    },
    docFooter: {
      prev: 'Previous',
      next: 'Next'
    },
    lastUpdated: {
      text: 'Last updated',
      formatOptions: {
        dateStyle: 'short',
        timeStyle: 'short'
      }
    },
  },
})
