import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://osika-innovation.github.io',
  base: '/prime',
  outDir: '../_site',
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [
    starlight({
      title: 'PRIME',
      description:
        'PRIME is an open-source effort to build the ultimate AI architecture from first principles: intelligence as compression into verified, composable, zero-cost executable laws running across local hardware and physical wave substrates.',
      tagline: 'Toward the Ultimate AI Architecture',
      social: [
        {
          icon: 'github',
          label: 'GitHub',
          href: 'https://github.com/Osika-Innovation/prime',
        },
      ],
      customCss: [
        './node_modules/katex/dist/katex.min.css',
        './src/styles/custom.css',
      ],
      sidebar: [
        {
          label: 'Start Here',
          items: [
            { label: 'Vision & Concept Compression Map', slug: 'foundations/vision' },
            { label: 'Quickstart, :8770 API & Roadmap', slug: 'developers/quickstart-roadmap' },
          ],
        },
        {
          label: 'The Four Pillars',
          items: [
            { label: '01 · Observer, FERN & Topology', slug: 'architecture/heart-mind-fern' },
            { label: '01B · Moving Observer Organism', slug: 'frontier/moving-observer-organism' },
            { label: '01C · Project Anthropos (Organism)', slug: 'frontier/project-anthropos' },
            { label: '01D · Project TELOS (Intention & Pincer)', slug: 'frontier/project-telos' },
            { label: '02–04 · Pincer, Memory & Ship of Theseus', slug: 'frontier/ship-of-theseus' },
            { label: 'Kernel Primitives (PATCH · GENE · GATE · PINCER)', slug: 'architecture/four-primitives' },
          ],
        },
        {
          label: 'Mathematical Foundations',
          items: [
            { label: 'Two Cats, Torus & Cracked Seam', slug: 'geometry/two-cats-torus-seam' },
            { label: 'Project Plato (Phases I–XVIII)', slug: 'geometry/project-plato' },
            { label: 'JEPA & Neuromorphic SSMs', slug: 'frontier/jepa-neuromorphic-ssm' },
          ],
        },
        {
          label: 'Hardware, Proofs & Atlases',
          items: [
            { label: 'Apple M5, Live Eye & Replicator', slug: 'physical/eml-replicator-native' },
            { label: '13 Live Atlases & 20 Lean 4 Proofs', slug: 'demos/interactive-atlas' },
          ],
        },
      ],
      head: [
        { tag: 'meta', attrs: { name: 'theme-color', content: '#fbfaf6' } },
        { tag: 'meta', attrs: { property: 'og:type', content: 'website' } },
        { tag: 'meta', attrs: { property: 'og:site_name', content: 'PRIME · Osika Innovation' } },
        { tag: 'meta', attrs: { property: 'og:title', content: 'PRIME — From Thinking Into Knowing' } },
        { tag: 'meta', attrs: { property: 'og:description', content: 'An open-source AI architecture built like an awakened observer: 5 living organs, interactive 3D model, 0-token verified knowing, 20 Pure-Init Lean 4 proofs & 13 live atlases.' } },
        { tag: 'meta', attrs: { property: 'og:url', content: 'https://osika-innovation.github.io/prime/' } },
        { tag: 'meta', attrs: { name: 'twitter:card', content: 'summary_large_image' } },
        { tag: 'meta', attrs: { name: 'twitter:title', content: 'PRIME — From Thinking Into Knowing' } },
        { tag: 'meta', attrs: { name: 'twitter:description', content: 'An AI built like an awakened observer: steady inner heart, selective attention, honest truth gate, and verified knowing at zero cloud token cost.' } },
      ],
    }),
  ],
});
