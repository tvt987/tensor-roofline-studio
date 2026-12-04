import React, { useMemo } from "react";
import { computeRooflineAnalysis, type RooflineParams } from "../engines/rooflineEngine";
import type { StudioTranslations } from "../i18n/translations";

interface SpeculativeLabTabProps {
  params: RooflineParams;
  t: StudioTranslations;
}

export const SpeculativeLabTab: React.FC<SpeculativeLabTabProps> = ({ params, t }) => {
  const specSweep = useMemo(() => {
    return [0, 1, 2, 3, 4, 5, 6, 8].map((k) => {
      const res = computeRooflineAnalysis({ ...params, speculativeK: k });
      return {
        k,
        speedup: res.speculativeSpeedup,
        expectedTokens: res.expectedTokensPerStep,
        tpotMs: res.tpotMs,
        throughputTokS: res.throughputTokS,
        costPer1m: res.costPer1mTokensUsd,
      };
    });
  }, [params]);

  const kvCompare = useMemo(() => {
    const fp16 = computeRooflineAnalysis({ ...params, kvPrecision: "FP16" });
    const fp8 = computeRooflineAnalysis({ ...params, kvPrecision: "FP8_E4M3" });
    const naive = computeRooflineAnalysis({ ...params, pagedAttention: false });
    const paged = computeRooflineAnalysis({ ...params, pagedAttention: true });
    return { fp16, fp8, naive, paged };
  }, [params]);

  return (
    <>
      <div className="two-col-equal">
        <div className="panel">
          <div className="panel-header">
            <h2 className="panel-title">{t.specKvQuantTitle}</h2>
            <span className="pill accent-cyan">{t.specKvDensityBadge}</span>
          </div>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>{t.colKvDtype}</th>
                  <th>{t.colKvPool}</th>
                  <th>{t.colMaxBatch}</th>
                  <th>{t.colDecodeTpot}</th>
                  <th>{t.colCost1m}</th>
                </tr>
              </thead>
              <tbody>
                <tr className={params.kvPrecision === "FP16" ? "selected-row" : ""}>
                  <td>FP16 (2B)</td>
                  <td>{kvCompare.fp16.kvPoolGb} GB</td>
                  <td>{kvCompare.fp16.maxBatchFit}</td>
                  <td>{kvCompare.fp16.tpotMs} ms</td>
                  <td>${kvCompare.fp16.costPer1mTokensUsd.toFixed(4)}</td>
                </tr>
                <tr className={params.kvPrecision === "FP8_E4M3" ? "selected-row" : ""}>
                  <td>FP8_E4M3 (1B)</td>
                  <td>{kvCompare.fp8.kvPoolGb} GB</td>
                  <td>{kvCompare.fp8.maxBatchFit}</td>
                  <td>{kvCompare.fp8.tpotMs} ms</td>
                  <td>${kvCompare.fp8.costPer1mTokensUsd.toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h2 className="panel-title">{t.specAllocTitle}</h2>
            <span className="pill accent-emerald">{t.specWasteCutBadge}</span>
          </div>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>{t.colAllocator}</th>
                  <th>{t.colWastePct}</th>
                  <th>{t.colKvNeeded}</th>
                  <th>{t.colMaxBatch}</th>
                  <th>{t.colStatus}</th>
                </tr>
              </thead>
              <tbody>
                <tr className={params.pagedAttention ? "selected-row" : ""}>
                  <td>PagedAttention + CoW</td>
                  <td>{kvCompare.paged.kvWastePct}%</td>
                  <td>{kvCompare.paged.kvPoolGb} GB</td>
                  <td>{kvCompare.paged.maxBatchFit}</td>
                  <td>{kvCompare.paged.oom ? "OOM" : "FIT"}</td>
                </tr>
                <tr className={!params.pagedAttention ? "selected-row" : ""}>
                  <td>Contiguous Static</td>
                  <td>{kvCompare.naive.kvWastePct}%</td>
                  <td>{kvCompare.naive.kvPoolGb} GB</td>
                  <td>{kvCompare.naive.maxBatchFit}</td>
                  <td>{kvCompare.naive.oom ? "OOM" : "FIT"}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            {t.specSweepTitle} (alpha = {params.speculativeAlpha.toFixed(2)})
          </h2>
          <span className="pill accent-copper">E[accepted] = (1 - a^(K+1)) / (1 - a)</span>
        </div>
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>{t.colDraftK}</th>
                <th>{t.colExpectedAcc}</th>
                <th>{t.colNetSpeedup}</th>
                <th>{t.colEffTpot}</th>
                <th>{t.colClusterTokS}</th>
                <th>{t.colCost1m}</th>
              </tr>
            </thead>
            <tbody>
              {specSweep.map((row) => (
                <tr
                  key={row.k}
                  className={row.k === params.speculativeK ? "selected-row" : ""}
                >
                  <td>K = {row.k}</td>
                  <td>{row.expectedTokens.toFixed(2)} tok</td>
                  <td>{row.speedup.toFixed(2)}x</td>
                  <td>{row.tpotMs.toFixed(2)} ms</td>
                  <td>{row.throughputTokS.toLocaleString()} tok/s</td>
                  <td>${row.costPer1m.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
};

export default SpeculativeLabTab;
