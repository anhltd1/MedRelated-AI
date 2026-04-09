export interface DrugSource {
  brand_name: string;
  generic_name: string;
  drug_class: string;
  diseases: string[];
  side_effects: string[];
  ingredients: string[];
  interactions: string[];
  score: number;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: DrugSource[];
  isStreaming?: boolean;
}
