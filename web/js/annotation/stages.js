export const PERMIAN_TRIASSIC_STAGES = Object.freeze([
    { period: "二叠纪", label: "阿瑟尔阶Asselian" },
    { period: "二叠纪", label: "萨克马尔阶Sakmarian" },
    { period: "二叠纪", label: "亚丁斯克阶Artinskian" },
    { period: "二叠纪", label: "空谷尔阶Kungurian" },
    { period: "二叠纪", label: "罗德阶Roadian" },
    { period: "二叠纪", label: "沃德阶Wordian" },
    { period: "二叠纪", label: "卡匹敦阶Capitanian" },
    { period: "二叠纪", label: "吴家坪阶Wuchiapingian" },
    { period: "二叠纪", label: "长兴阶Changhsingian" },
    { period: "三叠纪", label: "印度阶Induan" },
    { period: "三叠纪", label: "奥伦尼克阶Olenekian" },
    { period: "三叠纪", label: "安尼阶Anisian" },
    { period: "三叠纪", label: "拉丁阶Ladinian" },
    { period: "三叠纪", label: "卡尼阶Carnian" },
    { period: "三叠纪", label: "诺利阶Norian" },
    { period: "三叠纪", label: "瑞替阶Rhaetian" },
]);

export const PERMIAN_TRIASSIC_STAGE_LABELS = new Set(
    PERMIAN_TRIASSIC_STAGES.map((stage) => stage.label)
);
