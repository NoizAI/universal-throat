/**
 * Live controls for the newly introduced Spoken-English engine variables (Exps 200–239+):
 * Glottis (chink, OQ offset, Psub→F0 coupling, closed-phase sheen),
 * Tract (articulator damping ζ, Flanagan lip radiation, Ishizaka wall damping, turbulence boost),
 * and Prosody (speaking register F0, accent excursion, phrase-final taper & roughness).
 */
import { useStore } from "../store.ts";
import { useSpeech } from "../speech.ts";
import { EncoderPages, type EncoderPage } from "./Encoder.tsx";

const pct = (v: number) => ({ value: String(Math.round(v * 100)), unit: "%" });
const mult = (v: number) => ({ value: v.toFixed(2), unit: "×" });
const signed = (v: number) => ({ value: `${v >= 0 ? "+" : ""}${v.toFixed(2)}`, unit: "" });

export function SpeechControls() {
  const f0 = useStore((s) => s.source.f0);
  const setSource = useStore((s) => s.setSource);
  const tuning = useSpeech((s) => s.tuning);
  const setTuning = useSpeech((s) => s.setTuning);
  const accent = useSpeech((s) => s.accent);
  const phraseTaper = useSpeech((s) => s.phraseTaper);
  const setPlanner = useSpeech((s) => s.setPlanner);

  const pages: EncoderPage[] = [
    {
      name: "Glottis",
      encoders: [
        {
          label: "Chink",
          value: tuning.chinkScale,
          min: 0,
          max: 1.5,
          onChange: (v) => setTuning({ chinkScale: v }),
          format: mult,
        },
        {
          label: "OQ offset",
          value: tuning.oqOffset,
          min: -0.15,
          max: 0.2,
          onChange: (v) => setTuning({ oqOffset: v }),
          format: signed,
        },
        {
          label: "P→F0",
          value: tuning.f0PerCm,
          min: 0,
          max: 1.2,
          onChange: (v) => setTuning({ f0PerCm: v }),
          format: (v) => ({ value: v.toFixed(2), unit: "st" }),
        },
        {
          label: "Sheen",
          value: tuning.sheenScale,
          min: 0,
          max: 2.0,
          onChange: (v) => setTuning({ sheenScale: v }),
          format: mult,
        },
      ],
    },
    {
      name: "Tract",
      encoders: [
        {
          label: "Damping ζ",
          value: tuning.articZeta,
          min: 0.8,
          max: 1.5,
          onChange: (v) => setTuning({ articZeta: v }),
          format: (v) => ({ value: v.toFixed(2), unit: "ζ" }),
        },
        {
          label: "Lip rad",
          value: tuning.lipRad,
          min: 0.8,
          max: 2.2,
          onChange: (v) => setTuning({ lipRad: v }),
          format: mult,
        },
        {
          label: "Wall damp",
          value: tuning.wallDamping,
          min: 0.4,
          max: 2.0,
          onChange: (v) => setTuning({ wallDamping: v }),
          format: mult,
        },
        {
          label: "Turbulence",
          value: tuning.turbScale,
          min: 0.3,
          max: 2.0,
          onChange: (v) => setTuning({ turbScale: v }),
          format: mult,
        },
      ],
    },
    {
      name: "Prosody",
      encoders: [
        {
          label: "Pitch",
          value: f0,
          min: 55,
          max: 340,
          log: true,
          onChange: (v) => setSource({ f0: v }),
          format: (v) => ({ value: v.toFixed(0), unit: "Hz" }),
        },
        {
          label: "Accent",
          value: accent,
          min: 0,
          max: 0.45,
          onChange: (v) => setPlanner({ accent: v }),
          format: pct,
        },
        {
          label: "End taper",
          value: phraseTaper,
          min: 0,
          max: 0.06,
          onChange: (v) => setPlanner({ phraseTaper: v }),
          format: (v) => ({ value: (v * 1000).toFixed(0), unit: "mm²" }),
        },
        {
          label: "End rough",
          value: tuning.phraseRough,
          min: 0,
          max: 0.45,
          onChange: (v) => setTuning({ phraseRough: v }),
          format: pct,
        },
      ],
    },
  ];

  return <EncoderPages label="Speech engine" pages={pages} />;
}
