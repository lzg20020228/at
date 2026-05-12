<script setup>
import { useData } from 'vitepress'
const { theme } = useData()
</script>

<template>
  <footer id="aplos-footer">
    <p id="copyright">
      &copy; <b>{{ theme.footer?.author || '知识笔记' }}</b>, {{ new Date().getFullYear() }}
    </p>
    <small id="powered">
      Powered by <a href="https://vitepress.dev/">VitePress</a> with
      <a href="https://aplos.gxbs.me/">Aplós</a> style
    </small>
  </footer>
</template>
