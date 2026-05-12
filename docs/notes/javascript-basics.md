# JavaScript 基础

## 变量与类型

JavaScript 有 7 种原始类型和 1 种引用类型：

```js
// 原始类型
const str = 'hello'        // string
const num = 42             // number
const bool = true          // boolean
const undef = undefined    // undefined
const n = null             // null
const sym = Symbol('id')   // symbol
const big = 9007199254740991n // bigint

// 引用类型
const obj = { key: 'value' }  // object
```

## 闭包

闭包是指一个函数可以访问其外部作用域的变量，即使外部函数已经执行完毕。

```js
function createCounter() {
  let count = 0
  return {
    increment: () => ++count,
    getCount: () => count
  }
}

const counter = createCounter()
counter.increment() // 1
counter.increment() // 2
counter.getCount()  // 2
```

## Promise 与 async/await

```js
async function fetchData(url) {
  try {
    const response = await fetch(url)
    const data = await response.json()
    return data
  } catch (error) {
    console.error('请求失败:', error)
    throw error
  }
}
```

---

> 参考: MDN Web Docs
