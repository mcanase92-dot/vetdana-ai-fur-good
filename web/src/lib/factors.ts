// Human-view "factors you can act on": the ONLY features a rescuer can
// directly change. Biological / context attributes (gender, age_years, type,
// maturity_size, fur_length, health_score, quantity, state_* context) are
// never actionable and must never surface as advice (no more "Do: gender").
import type { Lang } from "../types";

export const ACTIONABLE_FEATURES: ReadonlySet<string> = new Set([
  "photo_amt",
  "fee_rm",
  "description_len",
  "video_amt",
  "is_neutered",
  "vaccinated",
  "dewormed",
  "img_brightness",
  "img_contrast",
  "img_sharpness",
  "img_dark_frac",
  "img_bright_frac",
  "img_center_focus",
  "img_aspect_ratio",
  "img_saturation",
  "img_edge_density",
  "img_center_luma_diff",
  "img_warmth",
  "img_color_entropy",
]);

interface TipPair {
  up: Record<Lang, string>;
  down: Record<Lang, string>;
}

// Per-feature pair of natural human tips: `up` = tip shown when the model
// says RAISING this feature lowers the long-stay risk, `down` = tip shown
// when LOWERING it lowers the risk. Plain human advice in EN/BM/ZH —
// never a raw "Do: <feature>" fallback.
export const FACTOR_TIPS: Record<string, TipPair> = {
  photo_amt: {
    up: {
      en: "Publish more clear photos — richer photo sets wait far less",
      bm: "Terbitkan lebih banyak foto jelas — set foto lengkap kurang menunggu",
      zh: "发布更多清晰照片——照片越丰富，等待时间越短",
    },
    down: {
      en: "More photos won't help much here — keep the ones you have sharp and clear",
      bm: "Tambah foto tidak terlalu membantu di sini — kekalkan foto yang tajam dan jelas",
      zh: "在这种情况下，增加照片帮助不大——保持现有照片清晰即可",
    },
  },
  video_amt: {
    up: {
      en: "Add a short video of the animal moving and playing",
      bm: "Tambah video pendek haiwan bergerak dan bermain",
      zh: "添加一段动物活动、玩耍的短视频",
    },
    down: {
      en: "A video is not the main lever for this animal — focus on photos and text",
      bm: "Video bukan tonggak utama untuk haiwan ini — fokus pada foto dan teks",
      zh: "视频并不是这只动物的关键——重点放在照片和文字上",
    },
  },
  description_len: {
    up: {
      en: "Write a fuller, warmer description (name, health, character, routines)",
      bm: "Tulis keterangan lebih lengkap dan mesra (nama, kesihatan, perwatakan, rutin)",
      zh: "写一段更完整、更有温度的描述（名字、健康、性格、作息）",
    },
    down: {
      en: "Description length is already generous — make every line earn its place",
      bm: "Keterangan sudah panjang — pastikan setiap ayat memberi nilai",
      zh: "描述长度已经足够——让每一行都物有所值",
    },
  },
  fee_rm: {
    up: {
      en: "Lower or waive the adoption fee — paid listings wait noticeably longer",
      bm: "Kurangkan atau hapus yuran pengambilan — listing berbayar lebih lama menunggu",
      zh: "降低或免除领养费——收费的领养信息等待明显更久",
    },
    down: {
      en: "A small, clearly justified fee can signal a cared-for animal",
      bm: "Yuran kecil yang wajar boleh menunjukkan haiwan itu dijaga dengan baik",
      zh: "合理的小额费用可以体现动物得到了良好照顾",
    },
  },
  is_neutered: {
    up: {
      en: "Spay / neuter the animal — a routine vet task that also prevents litters",
      bm: "Sterilkan haiwan — tugas veterinar rutin yang mengelak kelahiran tidak terancang",
      zh: "为动物做绝育——常规兽医手术，也能避免意外繁殖",
    },
    down: {
      en: "Sterilization is rarely the blocker here — weigh it with your vet anyway",
      bm: "Pemandulan jarang menjadi penghalang — bincangkan dengan veterinar anda",
      zh: "绝育在这里很少是主要障碍——但仍应与兽医商量",
    },
  },
  vaccinated: {
    up: {
      en: "Complete the vaccination course and say so in the listing",
      bm: "Lengkapkan vaksinasi dan nyatakannya dalam listing",
      zh: "完成疫苗接种，并在领养信息中注明",
    },
    down: {
      en: "Vaccination is not the bottleneck for this animal — keep the record tidy",
      bm: "Vaksinasi bukan penghalang untuk haiwan ini — simpan rekod dengan kemas",
      zh: "疫苗不是这只动物的瓶颈——保存好免疫记录即可",
    },
  },
  dewormed: {
    up: {
      en: "Deworm the animal and note the date in the listing",
      bm: "Kumuhkan cacing haiwan dan catatkan tarikhnya dalam listing",
      zh: "为动物驱虫，并在领养信息中注明日期",
    },
    down: {
      en: "Deworming is not the bottleneck here — mention the treatment you already did",
      bm: "Kawalan cacing bukan penghalang — nyatakan rawatan yang telah dibuat",
      zh: "驱虫不是这里的瓶颈——注明已做的处理即可",
    },
  },
  img_brightness: {
    up: {
      en: "Use natural light — a brighter, well-lit photo reads as more trustworthy",
      bm: "Guna cahaya asli — foto lebih terang nampak lebih boleh dipercayai",
      zh: "使用自然光——明亮的照片更让人信任",
    },
    down: {
      en: "Avoid over-brightened, washed-out photos — soft daylight is ideal",
      bm: "Elak foto terlalu terang / pudar — cahaya siang lembut lebih ideal",
      zh: "避免过曝、发白的照片——柔和的日光最好",
    },
  },
  img_contrast: {
    up: {
      en: "Choose a photo where the animal stands clearly apart from the background",
      bm: "Pilih foto yang memaparkan haiwan menonjol berbanding latar belakang",
      zh: "选择主体与背景分离明显的照片",
    },
    down: {
      en: "Lower the harsh contrast — soft, even light flatters rescue animals",
      bm: "Kurangkan kontras keras — cahaya lembut sekata lebih menarik",
      zh: "降低生硬的对比——柔和均匀的光线更好看",
    },
  },
  img_sharpness: {
    up: {
      en: "Re-shoot steady or in better light — a crisp focus on the face wins clicks",
      bm: "Ambil semula dengan tangan stabil / cahaya lebih baik — fokus wajah jelas lebih menyerlah",
      zh: "稳住再拍或加强光线——清晰的面部焦点更吸引点击",
    },
    down: {
      en: "Sharpness is fine here — keep the lens clean and favour daylight",
      bm: "Keketasan sudah baik — pastikan kanta bersih dan cahaya asli",
      zh: "这里清晰度没问题——保持镜头干净、多用日光",
    },
  },
  img_dark_frac: {
    up: {
      en: "Bring the subject out of shadow — dark photos get skipped by donors",
      bm: "Keluarkan subjek daripada bayang — foto gelap sering dilepaskan penderma",
      zh: "让主体离开阴影——昏暗的照片常被捐赠者跳过",
    },
    down: {
      en: "The scene is bright enough — lift the face slightly if it sits in shade",
      bm: "Cahaya sudah cukup — cerahkan sedikit wajah jika berada di kawasan teduh",
      zh: "画面亮度足够——面部在暗处时稍微提亮",
    },
  },
  img_bright_frac: {
    up: {
      en: "Let more warm daylight in — bright, happy photos attract sponsors",
      bm: "Benarkan lebih banyak cahaya siang — foto ceria dan terang menarik penaja",
      zh: "引入更多温暖的日光——明亮欢快的照片更吸引赞助",
    },
    down: {
      en: "Trim blown-out highlights — a plain wall or paper works great as backdrop",
      bm: "Kurangkan bahagian terlebih cahaya — dinding atau kertas polosan sesuai sebagai latar",
      zh: "压掉过曝的高光——素色墙面或纸张是很好的背景",
    },
  },
  img_center_focus: {
    up: {
      en: "Frame the animal's face near the centre of the photo",
      bm: "Bingkaikan wajah haiwan dekat bahagian tengah foto",
      zh: "把动物的脸放在画面中心附近",
    },
    down: {
      en: "Move the animal away from the edges — centred faces get more clicks",
      bm: "Jauhkan haiwan daripada tepi bingkai — wajah di tengah lebih diklik",
      zh: "不要让动物贴边——居中的脸更吸引点击",
    },
  },
  img_aspect_ratio: {
    up: {
      en: "Crop to a landscape 4:3 framing — it fills campaign cards best",
      bm: "Potong kepada bingkai landskap 4:3 — paling sesuai untuk kad kempen",
      zh: "裁剪为 4:3 横构图——最适合项目卡片展示",
    },
    down: {
      en: "Crop to a landscape 4:3 framing — it fills campaign cards best",
      bm: "Potong kepada bingkai landskap 4:3 — paling sesuai untuk kad kempen",
      zh: "裁剪为 4:3 横构图——最适合项目卡片展示",
    },
  },
  img_saturation: {
    up: {
      en: "Let the coat colours come through naturally — gentle sunlight helps",
      bm: "Biarkan warna bulu nampak asli — cahaya lembut membantu",
      zh: "让毛色自然呈现——柔和的阳光有帮助",
    },
    down: {
      en: "Ease off heavy filters — natural coat colour builds trust",
      bm: "Elak penapis tebal — warna bulu asli lebih meyakinkan",
      zh: "避免浓重滤镜——自然的毛色更可信",
    },
  },
  img_edge_density: {
    up: {
      en: "Shoot against a plain backdrop so the animal stands out",
      bm: "Ambil dengan latar polosan supaya haiwan menyerlah",
      zh: "用简洁背景拍摄，让动物更突出",
    },
    down: {
      en: "Simplify the background — a busy scene pulls eyes off the animal",
      bm: "Mudahkan latar — suasana sesak mengalihkan perhatian daripada haiwan",
      zh: "简化背景——杂乱的场景会抢走主体",
    },
  },
  img_center_luma_diff: {
    up: {
      en: "Light the face better — faces brighter than the background get clicked",
      bm: "Ceriaikan wajah — wajah lebih cerah daripada latar lebih menarik klik",
      zh: "把脸照亮——比背景更亮的脸更吸引点击",
    },
    down: {
      en: "Brighten the face relative to the background — avoid backlit shots",
      bm: "Cerahkan wajah berbanding latar — elak foto melawan cahaya",
      zh: "相对背景提亮面部——避免逆光拍摄",
    },
  },
  img_warmth: {
    up: {
      en: "Golden-hour light gives a warm, inviting photo",
      bm: "Cahaya keemasan memberi foto yang hangat dan menyenangkan",
      zh: "黄金时段的光线让照片温暖动人",
    },
    down: {
      en: "Dodge orange casts — neutral daylight keeps the coat true",
      bm: "Elak rona jingga — cahaya siang neutral mengekalkan warna bulu sebenar",
      zh: "避免偏橙的色偏——中性日光还原真实毛色",
    },
  },
  img_color_entropy: {
    up: {
      en: "A lively, colourful photo helps — plain walls flatten the scene",
      bm: "Foto berwarna-warni lebih hidup — dinding polosan nampak hambar",
      zh: "活泼多彩的照片更好——素墙会让画面平淡",
    },
    down: {
      en: "Too much clutter competes with the animal — keep the frame simple",
      bm: "Terlalu banyak objek mengganggu — kekalkan bingkai yang kemas",
      zh: "杂物太多会抢主体——保持画面简洁",
    },
  },
};

/** True when the model's SHAP direction for this feature calls for RAISING it. */
export function factorDir(
  cContribution: number,
  featureValue: number | undefined,
  meanValue: number | undefined
): boolean {
  if (featureValue === undefined || meanValue === undefined) return cContribution > 0;
  if (featureValue > meanValue) return cContribution < 0;
  if (featureValue < meanValue) return cContribution > 0;
  return cContribution > 0;
}

/**
 * Direction-correct human tip in the requested language for actionable
 * features; `null` for anything a rescuer cannot act on (gender, age, ...).
 */
export function factorTip(
  name: string,
  cContribution: number,
  lang: Lang,
  featureValue?: number,
  meanValue?: number
): string | null {
  const tips = FACTOR_TIPS[name];
  if (!tips || !ACTIONABLE_FEATURES.has(name)) return null;
  const side = factorDir(cContribution, featureValue, meanValue) ? tips.up : tips.down;
  return side[lang];
}
