/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#0a0e17',
          900: '#0b1120',
          850: '#0f1629',
          800: '#111827',
          750: '#151b2e',
          700: '#1a2235',
        },
        accent: {
          cyan: '#22d3ee',
          blue: '#0ea5e9',
          teal: '#14b8a6',
        },
      },
      fontFamily: {
        sans: ['Inter', 'Segoe UI', 'system-ui', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
