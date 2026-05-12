<script setup>
import DefaultTheme from 'vitepress/theme'
import Navigation from './Navigation.vue'
import Footer from './Footer.vue'
</script>

<template>
  <Navigation />
  <DefaultTheme.Layout>
    <template #layout-top></template>
    <template #layout-bottom>
      <Footer />
    </template>
  </DefaultTheme.Layout>
</template>
