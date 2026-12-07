import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    target: 'esnext',
    modulePreload: {
      resolveDependencies(_filename, deps) {
        return deps.filter(
          (dep) =>
            !dep.includes('ProjectDocsDrawer') &&
            !dep.includes('workbench-deep') &&
            !dep.includes('postprocessing') &&
            !dep.includes('three-postprocessing'),
        );
      },
    },
    rollupOptions: {
      output: {
        manualChunks(id) {
          // Rule 5: Normalize Windows path separators so vendor chunks never collapse into index.js
          const n = id.split('\\').join('/');

          if (
            n.includes('vite/preload-helper') ||
            n.includes('preload-helper') ||
            n.includes('node_modules/react/') ||
            n.includes('node_modules/react-dom/') ||
            n.includes('node_modules/scheduler/')
          ) {
            return 'react-vendor';
          }
          if (
            n.includes('node_modules/three/examples/jsm/postprocessing/') ||
            n.includes('node_modules/three/examples/jsm/shaders/')
          ) {
            return 'three-postprocessing';
          }
          if (n.includes('node_modules/three/')) {
            return 'three-vendor';
          }
          if (
            n.includes('/src/engines/rooflineEngine') ||
            n.includes('/src/engines/tensorCorePhysics') ||
            n.includes('/src/engines/observatoryModel') ||
            n.includes('/src/engines/rooflineActivityDirector') ||
            n.includes('/src/i18n/')
          ) {
            return 'studio-core';
          }
          if (
            n.includes('/src/graphics/') ||
            n.includes('/src/scene/') ||
            n.includes('/src/components/RooflineObservatoryStage') ||
            n.includes('/src/engines/rooflineAudioFoley') ||
            n.includes('/src/engines/rooflineGuidedTour')
          ) {
            return 'observatory-3d';
          }
          // Rule 5: Group ALL below-the-fold analytical modules into ONE deferred workbench-deep chunk
          if (
            n.includes('/src/components/DeepWorkbench') ||
            n.includes('/src/components/RooflineChartCanvas') ||
            n.includes('/src/components/SpeculativeLabTab') ||
            n.includes('/src/components/FinOpsDeployTab') ||
            n.includes('/src/components/DisaggregatedDistServeTab') ||
            n.includes('/src/components/QueueSlaNvfp4Tab') ||
            n.includes('/src/components/HbmBlockMatrix3D')
          ) {
            return 'workbench-deep';
          }
          return undefined;
        },
      },
    },
  },
});
