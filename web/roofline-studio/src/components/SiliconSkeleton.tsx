import React from "react";

interface SiliconSkeletonProps {
  variant?: "canvas" | "tab";
  label?: string;
}

export const SiliconSkeleton: React.FC<SiliconSkeletonProps> = ({
  variant = "canvas",
  label = "PHOTOLITHOGRAPHY ENGINE HYDRATING MODULE...",
}) => {
  return (
    <div
      className={`silicon-skeleton ${variant === "tab" ? "silicon-skeleton-tab" : ""}`}
      role="status"
      aria-live="polite"
    >
      <div className="silicon-scanline" />
      <div className="silicon-die-grid">
        <div className="silicon-die-cell" />
        <div className="silicon-die-cell" />
        <div className="silicon-die-cell" />
        <div className="silicon-die-cell" />
      </div>
      <span className="silicon-skeleton-label">{label}</span>
    </div>
  );
};

export default SiliconSkeleton;
