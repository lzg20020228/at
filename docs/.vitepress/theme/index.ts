import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'

// Aplós 颜色系统（绿色配色）
import './colors.scss'
// Aplós CSS 变量
import 'aplos/src/styles/_variables.scss'

import './style.css'
import Layout from './Layout.vue'

export default {
  extends: DefaultTheme,
  Layout
} satisfies Theme
