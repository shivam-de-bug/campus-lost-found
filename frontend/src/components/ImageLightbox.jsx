import { useEffect } from "react";
import { createPortal } from "react-dom";

export default function ImageLightbox({ src, alt, onClose }) {
  useEffect(() => {
    const handleKey = (e) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", handleKey);
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", handleKey);
      document.body.style.overflow = "";
    };
  }, [onClose]);

  return createPortal(
    <div
      className="lightbox-overlay"
      onClick={(e) => {
        e.stopPropagation();
        onClose();
      }}
    >
      <img
        src={src}
        alt={alt || "Full size preview"}
        className="lightbox-img"
        onClick={(e) => e.stopPropagation()}
      />
      <button
        type="button"
        className="lightbox-close"
        onClick={(e) => {
          e.stopPropagation();
          onClose();
        }}
        aria-label="Close image preview"
      >
        <i className="fas fa-times"></i>
      </button>
    </div>,
    document.body
  );
}
