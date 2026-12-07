export { ObsidianLabPMREM, CleanroomFloodPMREM, type StudioPmremRig } from './proceduralPmrem';

export {
  DisposableRegistry,
  createBrushedMetalPbr,
  createOpticalBreadboardPbr,
  createSiliconDiePbr,
  createArchitecturalWoodPbr,
  type DisposableResource,
  type PbrTextureStack,
} from './proceduralPbrFoundry';

export {
  createRooflineCanopyMaterial,
  createRooflineFacadeMaterial,
  createHbmPagedBlockMaterial,
  createSramTileFlowMaterial,
  createSystolicMmaMaterial,
  createSectionCutawayMaterial,
} from './tensorShaders';

export {
  detectRenderTier,
  createScratchPool,
  clampDeltaTime,
  computeHeroLineOfSight,
  inspectSceneTelemetry,
  publishStageMetrics,
  StudioStageRuntime,
  type RenderTier,
  type TvtStageMetrics,
  type StageScratchPool,
  type StudioStageRuntimeOptions,
  type StageFrameCallback,
} from './studioStageRuntime';

export { applyWorldBoxUVs, createContactShadowTexture } from './geometryUtils';

export {
  isIntegratedOrSoftwareGpu,
  shouldEnableLazyBloom,
  createLazyBloomComposer,
  type LazyBloomComposerHandle,
  type LazyBloomComposerOptions,
} from './lazyPostProcessing';
