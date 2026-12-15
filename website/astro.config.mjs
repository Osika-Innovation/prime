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
        'PRIME is an open-source intelligence architecture that discovers verified mathematical laws, compiles recurring work into local zero-token skills, and runs adaptive 4-layer memory across software, Apple Silicon, and physical wave systems.',
      tagline: 'Intelligence That Learns by Building Skills',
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
          label: 'Foundations',
          items: [
            { label: 'Vision & Epistemic Contract', slug: 'foundations/vision' },
          ],
        },
        {
          label: 'Core Architecture',
          items: [
            { label: 'PATCH, GENE, GATE & PINCER', slug: 'architecture/four-primitives' },
            { label: 'Heart–Mind, Three Shells, FERN & LOGOS DNA', slug: 'architecture/heart-mind-fern' },
          ],
        },
        {
          label: 'Geometric Dynamics',
          items: [
            { label: 'Two Cats, Toroidal States & Cracked Seam', slug: 'geometry/two-cats-torus-seam' },
            { label: 'Project Plato, E8, Hopf & Cyclotomics', slug: 'geometry/project-plato' },
          ],
        },
        {
          label: 'Architectural Frontier',
          items: [
            { label: 'The Ship of Theseus (Self-Compiling Loop)', slug: 'frontier/ship-of-theseus' },
            { label: 'The Moving Observer Organism', slug: 'frontier/moving-observer-organism' },
            { label: 'Ultimate JEPA & Neuromorphic SSMs', slug: 'frontier/jepa-neuromorphic-ssm' },
          ],
        },
        {
          label: 'Embodiment & Silicon',
          items: [
            { label: 'Physical PRIME, EML, M5 & Replicator', slug: 'physical/eml-replicator-native' },
          ],
        },
        {
          label: 'Observatory & Proofs',
          items: [
            { label: 'Interactive Atlases, Demos & Lean 4', slug: 'demos/interactive-atlas' },
          ],
        },
        {
          label: 'Developers',
          items: [
            { label: 'Quickstart, Contracts & Roadmap', slug: 'developers/quickstart-roadmap' },
          ],
        },
      ],
      head: [
        { tag: 'meta', attrs: { name: 'theme-color', content: '#070a12' } },
        { tag: 'meta', attrs: { property: 'og:type', content: 'website' } },
        { tag: 'meta', attrs: { property: 'og:site_name', content: 'PRIME · Osika Innovation' } },
        { tag: 'meta', attrs: { property: 'og:title', content: 'PRIME — Intelligence That Learns by Building Verified Skills' } },
        { tag: 'meta', attrs: { property: 'og:description', content: 'Open-source intelligence architecture: Ship of Theseus self-compiling loop, 4-layer adaptive memory, Dual-Torus Moving Observer, 19 Pure-Init Lean 4 proofs & 8 live interactive atlases.' } },
        { tag: 'meta', attrs: { property: 'og:url', content: 'https://osika-innovation.github.io/prime/' } },
        { tag: 'meta', attrs: { name: 'twitter:card', content: 'summary_large_image' } },
        { tag: 'meta', attrs: { name: 'twitter:title', content: 'PRIME — Intelligence That Learns by Building Verified Skills' } },
        { tag: 'meta', attrs: { name: 'twitter:description', content: 'Discover the law, prove it in a sealed sandbox, and run it locally forever at zero AI token cost.' } },
      ],
    }),
  ],
});
