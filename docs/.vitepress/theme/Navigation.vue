<script setup>
import { ref, onMounted } from 'vue'
import { useData } from 'vitepress'

const { site, theme } = useData()
const currentPath = ref('/')

onMounted(() => {
  currentPath.value = window.location.pathname
  if (typeof window !== 'undefined') {
    const origPush = history.pushState
    history.pushState = function (...args) {
      origPush.apply(this, args)
      currentPath.value = window.location.pathname
    }
    window.addEventListener('popstate', () => {
      currentPath.value = window.location.pathname
    })
  }
})

const isActive = (link) => {
  if (link === '/') return currentPath.value === '/'
  return currentPath.value.startsWith(link)
}
</script>

<template>
  <div class="aplos-nav">
    <ul>
      <li id="nav-title">
        <a href="/">{{ theme.nav?.title || site.title }}</a>
      </li>
      <template v-for="item in theme.nav" :key="item.link">
        <li v-if="item.link !== '/'">
          <a
            :href="item.link"
            :class="{ active: isActive(item.link) }"
          >{{ item.text }}</a>
        </li>
      </template>
    </ul>
  </div>
</template>
