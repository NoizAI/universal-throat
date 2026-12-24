/**
 * Compact 20×20 SVG character-accessory badges shown on built-in preset voice cards in SpeakStudio.
 * Returns null for "default" and custom/cloned voices so cloned cards keep their clean default look.
 */
import { getVoiceAccessory } from "../render/voiceAccessories.ts";
import type { UiLang } from "../i18n.ts";

export function VoiceAccessoryIcon({ presetId, lang = "zh" }: { presetId: string; lang?: UiLang }) {
  const spec = getVoiceAccessory(presetId);
  if (!spec) return null;

  const title = lang === "zh" ? spec.labelZh : lang === "ja" ? spec.labelJa : spec.labelEn;

  return (
    <span
      className="st-voice-acc"
      style={{ "--acc": spec.accent } as React.CSSProperties}
      title={title}
      aria-hidden="true"
    >
      <svg viewBox="0 0 20 20" width="16" height="16" fill="none">
        {spec.kind === "pearl_set" && (
          <>
            <path d="M4.2 8.5c1.5 4.2 10.1 4.2 11.6 0" stroke={spec.accent} strokeWidth="1.1" strokeOpacity="0.45" />
            <circle cx="5.2" cy="10.4" r="1.45" fill={spec.accent} />
            <circle cx="7.4" cy="12.1" r="1.55" fill={spec.accent} />
            <circle cx="10" cy="12.7" r="1.75" fill="#fff7ed" stroke={spec.accent} strokeWidth="0.7" />
            <circle cx="12.6" cy="12.1" r="1.55" fill={spec.accent} />
            <circle cx="14.8" cy="10.4" r="1.45" fill={spec.accent} />
            <circle cx="10" cy="5.6" r="1.5" fill={spec.accent} />
          </>
        )}

        {spec.kind === "gold_glasses" && (
          <>
            <circle cx="6.2" cy="10.4" r="3.1" stroke={spec.accent} strokeWidth="1.45" fill={spec.accent} fillOpacity="0.14" />
            <circle cx="13.8" cy="10.4" r="3.1" stroke={spec.accent} strokeWidth="1.45" fill={spec.accent} fillOpacity="0.14" />
            <path d="M9.3 10.1c.4-.5 1-.5 1.4 0" stroke={spec.accent} strokeWidth="1.35" strokeLinecap="round" />
            <path d="M2.2 9.4l1 .4M17.8 9.4l-1 .4" stroke={spec.accent} strokeWidth="1.25" strokeLinecap="round" />
          </>
        )}

        {spec.kind === "star_ribbon" && (
          <>
            <path d="M3.5 13.5c3.5 1.4 9.5 1.4 13 0" stroke={spec.accent} strokeWidth="1.7" strokeLinecap="round" />
            <path
              d="M10 4.2l1.25 3.15 3.15 1.25-3.15 1.25L10 13l-1.25-3.15L5.6 8.6l3.15-1.25L10 4.2Z"
              fill="#fef08a"
              stroke={spec.accent}
              strokeWidth="0.8"
              strokeLinejoin="round"
            />
          </>
        )}

        {spec.kind === "broadcast_mic" && (
          <>
            <rect x="7.4" y="3.2" width="5.2" height="7.4" rx="2.6" fill={spec.accent} fillOpacity="0.22" stroke={spec.accent} strokeWidth="1.4" />
            <path d="M5.4 8.6a4.6 4.6 0 0 0 9.2 0M10 13.2v2.4" stroke={spec.accent} strokeWidth="1.35" strokeLinecap="round" />
            <path d="M6.4 16.5l3.6-1.4 3.6 1.4-3.6 1.4-3.6-1.4Z" fill={spec.accent} />
          </>
        )}

        {spec.kind === "cloud_scarf" && (
          <>
            <rect x="4" y="6.2" width="12" height="4.4" rx="2.2" fill={spec.accent} fillOpacity="0.25" stroke={spec.accent} strokeWidth="1.4" />
            <path d="M11.6 10.6v5.2l2.6-1.2v-4" fill={spec.accent} fillOpacity="0.45" stroke={spec.accent} strokeWidth="1.3" strokeLinejoin="round" />
            <path d="M6.2 8.4h5.4" stroke="#e0f2fe" strokeWidth="1.2" strokeLinecap="round" />
          </>
        )}

        {spec.kind === "monocle_stache" && (
          <>
            <circle cx="11.4" cy="6.8" r="3" stroke={spec.accent} strokeWidth="1.4" fill={spec.accent} fillOpacity="0.14" />
            <path d="M14.2 8.2c.8 1.8.8 3.6.3 5.2" stroke={spec.accent} strokeWidth="1" strokeDasharray="1.3 1.3" strokeLinecap="round" />
            <path
              d="M4.2 14.2c1.2 1.1 2.8.8 4.4-.4.9-.7 1.9-.7 2.8 0 1.6 1.2 3.2 1.5 4.4.4"
              stroke={spec.accent}
              strokeWidth="2.1"
              strokeLinecap="round"
            />
          </>
        )}

        {spec.kind === "round_glasses" && (
          <>
            <circle cx="6.2" cy="9.2" r="3.1" stroke={spec.accent} strokeWidth="1.7" fill={spec.accent} fillOpacity="0.14" />
            <circle cx="13.8" cy="9.2" r="3.1" stroke={spec.accent} strokeWidth="1.7" fill={spec.accent} fillOpacity="0.14" />
            <path d="M9.3 9.2h1.4" stroke={spec.accent} strokeWidth="1.6" />
            <path d="M5.2 15c2.6 1.1 7 1.1 9.6 0" stroke={spec.accent} strokeWidth="1.9" strokeLinecap="round" strokeOpacity="0.7" />
          </>
        )}

        {spec.kind === "neck_headphones" && (
          <>
            <path d="M4.4 11.4a5.6 5.6 0 0 1 11.2 0" stroke={spec.accent} strokeWidth="1.6" strokeLinecap="round" />
            <rect x="3" y="10.4" width="3.1" height="5.2" rx="1.4" fill={spec.accent} fillOpacity="0.35" stroke={spec.accent} strokeWidth="1.35" />
            <rect x="13.9" y="10.4" width="3.1" height="5.2" rx="1.4" fill={spec.accent} fillOpacity="0.35" stroke={spec.accent} strokeWidth="1.35" />
          </>
        )}

        {spec.kind === "cateye_choker" && (
          <>
            <path d="M3 8.4l1.8-1.3c1.6 0 3.2.8 4.4 2.1h1.6c1.2-1.3 2.8-2.1 4.4-2.1L17 8.4c-.5 2.4-2.1 3.4-4 3.4-1.3 0-2.3-.7-3-1.8-.7 1.1-1.7 1.8-3 1.8-1.9 0-3.5-1-4-3.4Z" stroke={spec.accent} strokeWidth="1.35" fill={spec.accent} fillOpacity="0.18" strokeLinejoin="round" />
            <path d="M5.2 15h9.6" stroke={spec.accent} strokeWidth="1.7" strokeLinecap="round" />
            <circle cx="10" cy="15" r="1.4" fill="#fce7f3" stroke={spec.accent} strokeWidth="0.9" />
          </>
        )}

        {spec.kind === "silver_hoop" && (
          <>
            <circle cx="7.2" cy="8.4" r="3.4" stroke={spec.accent} strokeWidth="1.5" />
            <path d="M13.5 6.4v4.4" stroke={spec.accent} strokeWidth="1.2" strokeLinecap="round" />
            <path d="M13.5 10.6l2 2.9-2 2.4-2-2.4 2-2.9Z" fill="#93c5fd" fillOpacity="0.45" stroke={spec.accent} strokeWidth="1.25" strokeLinejoin="round" />
          </>
        )}

        {spec.kind === "pink_bow" && (
          <>
            <path d="M10 10L4.4 6.6v6.8L10 10Zm0 0l5.6-3.4v6.8L10 10Z" fill={spec.accent} fillOpacity="0.32" stroke={spec.accent} strokeWidth="1.35" strokeLinejoin="round" />
            <circle cx="10" cy="10" r="1.7" fill="#fce7f3" stroke={spec.accent} strokeWidth="1.2" />
            <path d="M8.8 11.4l-1.5 4.2M11.2 11.4l1.5 4.2" stroke={spec.accent} strokeWidth="1.3" strokeLinecap="round" />
          </>
        )}

        {spec.kind === "sakura_clip" && (
          <>
            {[0, 72, 144, 216, 288].map((deg) => (
              <ellipse
                key={deg}
                cx="10"
                cy="6.3"
                rx="2.1"
                ry="3.1"
                fill={spec.accent}
                fillOpacity="0.38"
                stroke={spec.accent}
                strokeWidth="1.15"
                transform={`rotate(${deg} 10 10)`}
              />
            ))}
            <circle cx="10" cy="10" r="1.6" fill="#fef08a" />
          </>
        )}

        {spec.kind === "sailor_tie" && (
          <>
            <path d="M3.8 6.4h12.4l-2.1 4.4H5.9L3.8 6.4Z" fill={spec.accent} fillOpacity="0.22" stroke={spec.accent} strokeWidth="1.3" strokeLinejoin="round" />
            <path d="M10 10.8l-3.2 4.8h2.2l1-1.9 1 1.9h2.2L10 10.8Z" fill={spec.accent} />
            <circle cx="10" cy="10.4" r="1.5" fill="#f8fafc" stroke={spec.accent} strokeWidth="1.1" />
          </>
        )}

        {spec.kind === "rect_glasses_tie" && (
          <>
            <rect x="3" y="5.6" width="5.8" height="3.8" rx="1" stroke={spec.accent} strokeWidth="1.45" fill={spec.accent} fillOpacity="0.16" />
            <rect x="11.2" y="5.6" width="5.8" height="3.8" rx="1" stroke={spec.accent} strokeWidth="1.45" fill={spec.accent} fillOpacity="0.16" />
            <path d="M8.8 7.4h2.4" stroke={spec.accent} strokeWidth="1.4" />
            <path d="M10 10.8l1.6 1.4-1.6 4.8-1.6-4.8 1.6-1.4Z" fill={spec.accent} />
          </>
        )}

        {spec.kind === "earcuff_chain" && (
          <>
            <path d="M4.2 6.8a5.8 5.8 0 0 0 11.6 0" stroke={spec.accent} strokeWidth="1.3" strokeLinecap="round" />
            <rect x="8.7" y="11.4" width="2.6" height="5.2" rx="0.9" fill={spec.accent} fillOpacity="0.32" stroke={spec.accent} strokeWidth="1.25" />
            <path d="M10 13v2" stroke="#f8fafc" strokeWidth="1.2" strokeLinecap="round" />
          </>
        )}
      </svg>
    </span>
  );
}
