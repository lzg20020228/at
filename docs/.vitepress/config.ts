import { defineConfig } from 'vitepress'

export default defineConfig({
  title: '知识笔记',
  description: '个人分析与学习记录',
  lang: 'zh-CN',

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/logo.svg' }]
  ],

  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '笔记', link: '/notes/' },
      { text: '指南', link: '/guide/' }
    ],

    sidebar: {
      '/notes/': [
        {
          text: '知识笔记',
          items: [
            { text: 'JavaScript 基础', link: '/notes/javascript-basics' },
            { text: 'CSS 布局技巧', link: '/notes/css-layout' },
            { text: 'AdaGRPO-v2 技术方案', link: '/notes/AdaGRPO-v2技术方案报告' }
          ]
        },
        {
          text: '实验记录',
          items: [
            { text: '实验总览', link: '/notes/experiments' },
            { text: 'Flexbox vs Grid 性能测试', link: '/notes/exp-flexbox-grid' },
            { text: 'AdaGRPO 7B 实验', link: '/notes/exp_ada_grpo_7b' }
          ]
        }
      ],
      '/guide/': [
        {
          text: '指南',
          items: [
            { text: '简介', link: '/guide/' },
            { text: '快速开始', link: '/guide/getting-started' }
          ]
        }
      ]
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com' }
    ],

    search: {
      provider: 'local'
    },

    outline: {
      label: '页面导航'
    },

    docFooter: {
      prev: '上一篇',
      next: '下一篇'
    }
  }
})
