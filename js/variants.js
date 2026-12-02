// Model versions the phone can choose between, for the /optimize page.
// FP32 is the original export; int8 comes from scripts/quantize_models.py.
// The `offline` numbers were measured on a server with held-out data when the
// int8 files were made (models/variants.json has the full record); the page
// measures speed and agreement on the phone itself.
import { VISION_MODELS } from './vision.js';
import { AUDIO_MODELS } from './audio.js';
import { loadProfile } from './profile.js';

export const VARIANTS = {
  det: {
    base: 'yolo26n',
    ids: ['yolo26n', 'yolo26n-int8'],
    spec: (id) => VISION_MODELS[id],
    offline: {
      'yolo26n-int8': {
        data: 'coco128 images 65-128',
        320: { map50: [0.5271, 0.5156], map: [0.4002, 0.3948], f1: 0.9449 },
        640: { map50: [0.6307, 0.6302], map: [0.4783, 0.4709], f1: 0.9583 },
      },
    },
  },
  sound: {
    base: 'efficientat-mn04',
    ids: ['efficientat-mn04', 'efficientat-mn04-int8'],
    spec: (id) => AUDIO_MODELS[id],
    offline: {
      'efficientat-mn04-int8': { data: 'ESC-50 fold 5, 100 clips', top1: 0.97, top5: 0.926 },
    },
  },
};

// The model a live feature should load: the saved choice if it is valid, else FP32.
export function chosenModel(kind, profile = loadProfile()) {
  const v = VARIANTS[kind];
  const id = profile?.models?.[kind];
  return v.ids.includes(id) ? id : v.base;
}

export const isInt8 = (id) => /-int8$/.test(id);
