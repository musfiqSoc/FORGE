/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: { 950: '#080b0f', 900: '#0c1015', 800: '#11161d', 700: '#171e27', 600: '#212a35', 500: '#2c3745' },
        fg: { DEFAULT: '#e7edf4', mute: '#93a1b3', dim: '#64748a' },
        cy: '#22d3ee', tl: '#2dd4bf', am: '#f5b84a', rd: '#f0605d',
      },
      fontFamily: {
        sans: ['"Segoe UI Variable Display"', '"SF Pro Display"', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"SF Mono"', 'ui-monospace', 'Consolas', 'monospace'],
      },
    },
  },
  plugins: [],
};
