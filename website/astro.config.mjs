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
        'Recursive Representation Discovery, Executable Algebraic Genes, Dual-Torus State-Space Models & Universal Geometry Compilation.',
      tagline: 'Intelligence as Verified Representation Discovery',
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
        {
          tag: 'meta',
          attrs: {
            name: 'theme-color',
            content: '#070a12',
          },
        },
      ],
    }),
  ],
});
