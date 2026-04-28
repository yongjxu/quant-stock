# -*- coding: utf-8 -*-
"""
政策分析模块 - 两会/产业政策/货币财政/国际形势
"""
from datetime import date

POLICY_DB = [
    {
        "id": "NPC2025_AI",
        "category": "两会",
        "title": "2025两会：人工智能与新质生产力",
        "date": date(2025, 3, 5),
        "summary": (
            "政府工作报告将【加快发展新质生产力】列为首要任务，"
            "明确推进AI大模型、算力基础设施建设；"
            "设立【人工智能+】行动计划，鼓励各行业深度融合。"
        ),
        "direction": "利好",
        "intensity": 5,
        "sectors": ["人工智能", "算力/服务器", "半导体", "数据中心", "软件SaaS"],
        "etf_symbols": ["515010.SS", "159813.SZ", "512480.SS"],
        "stocks": [
            {"name": "中际旭创", "symbol": "300308.SZ", "logic": "AI算力光模块核心供应商，数据中心需求直接受益"},
            {"name": "寒武纪",   "symbol": "688256.SS",  "logic": "国产AI芯片龙头，政策重点支持国产算力替代"},
            {"name": "科大讯飞", "symbol": "002230.SZ",  "logic": "AI大模型应用龙头，政企市场加速落地"},
            {"name": "中科曙光", "symbol": "603019.SS",  "logic": "国产服务器、算力基础设施受益标的"},
            {"name": "恒生电子", "symbol": "600570.SS",  "logic": "金融AI化头部厂商，SaaS化加速"},
        ],
        "risk": "AI板块估值偏高，政策落地节奏及商业化变现是核心风险",
    },
    {
        "id": "NPC2025_NEV",
        "category": "两会",
        "title": "2025两会：新能源汽车与绿色制造",
        "date": date(2025, 3, 5),
        "summary": (
            "报告强调扩大新能源汽车下乡、以旧换新补贴延续；"
            "推动充电桩、换电站等基础设施建设；"
            "支持动力电池回收利用产业链发展。"
        ),
        "direction": "利好",
        "intensity": 4,
        "sectors": ["新能源汽车整车", "动力电池", "充电桩", "汽车零部件"],
        "etf_symbols": ["516160.SS", "159755.SZ"],
        "stocks": [
            {"name": "比亚迪",   "symbol": "002594.SZ", "logic": "新能源整车+电池双龙头，补贴政策直接受益"},
            {"name": "宁德时代", "symbol": "300750.SZ", "logic": "全球动力电池第一，两会政策多次点名支持"},
            {"name": "特锐德",   "symbol": "300001.SZ", "logic": "充电桩行业龙头，充电基础设施政策受益"},
            {"name": "汇川技术", "symbol": "300124.SZ", "logic": "新能源汽车电机控制系统核心供应商"},
            {"name": "璞泰来",   "symbol": "603659.SS",  "logic": "锂电负极材料龙头，动力电池产业链核心"},
        ],
        "risk": "新能源汽车渗透率已较高，价格战持续，关注毛利率压缩风险",
    },
    {
        "id": "NPC2025_CONSUME",
        "category": "两会",
        "title": "2025两会：扩大内需与消费提振",
        "date": date(2025, 3, 5),
        "summary": (
            "政府工作报告设定【大力提振消费】专项行动；"
            "发放消费券，推进服务消费扩容；"
            "推动家电、手机等以旧换新政策扩围延续。"
        ),
        "direction": "利好",
        "intensity": 4,
        "sectors": ["白酒/食品饮料", "家电", "零售百货", "餐饮旅游", "免税"],
        "etf_symbols": ["510150.SS", "159628.SZ"],
        "stocks": [
            {"name": "贵州茅台", "symbol": "600519.SS",  "logic": "白酒龙头，消费升级长期受益，政商务需求回暖"},
            {"name": "美的集团", "symbol": "000333.SZ",  "logic": "家电以旧换新受益，海外出口逻辑叠加"},
            {"name": "海尔智家", "symbol": "600690.SS",  "logic": "家电更新换代政策直接受益标的"},
            {"name": "中国中免", "symbol": "601888.SS",  "logic": "免税消费政策持续，入境旅游恢复受益"},
        ],
        "risk": "消费复苏节奏慢于预期，居民收入增长不及政策目标",
    },
    {
        "id": "NPC2025_INFRA",
        "category": "两会",
        "title": "2025两会：基础设施与新型城镇化",
        "date": date(2025, 3, 5),
        "summary": (
            "安排超长期特别国债2万亿元，支持【两重】项目；"
            "推进城中村改造和保障房建设；"
            "加大水利、能源、交通等传统基础设施投入。"
        ),
        "direction": "利好",
        "intensity": 4,
        "sectors": ["建筑央企", "建材", "水泥", "钢铁", "工程机械"],
        "etf_symbols": ["512170.SS", "159745.SZ"],
        "stocks": [
            {"name": "中国建筑", "symbol": "601668.SS",  "logic": "央企建筑龙头，超长期特别国债基建项目核心受益"},
            {"name": "中国铁建", "symbol": "601186.SS",  "logic": "铁路、公路重大工程，政策直接受益方"},
            {"name": "海螺水泥", "symbol": "600585.SS",  "logic": "水泥需求随基建投资回暖，龙头格局稳固"},
            {"name": "三一重工", "symbol": "600031.SS",  "logic": "工程机械需求与基建投资高度相关"},
            {"name": "东方雨虹", "symbol": "002271.SZ",  "logic": "保障房、城中村改造带动防水建材需求"},
        ],
        "risk": "地方政府财政压力，项目落地速度及回款周期存在不确定性",
    },
    {
        "id": "NPC2025_MEDICAL",
        "category": "两会",
        "title": "2025两会：医疗健康与人口政策",
        "date": date(2025, 3, 5),
        "summary": (
            "深化医疗体制改革，推进仿制药替代和创新药审批加速；"
            "加强生育政策配套，推动人口长期均衡发展；"
            "扩大养老服务供给，发展银发经济。"
        ),
        "direction": "利好",
        "intensity": 3,
        "sectors": ["创新药", "医疗器械", "CXO", "养老服务", "生育相关"],
        "etf_symbols": ["512170.SS", "159929.SZ"],
        "stocks": [
            {"name": "恒瑞医药", "symbol": "600276.SS",  "logic": "创新药龙头，审批加速直接受益"},
            {"name": "迈瑞医疗", "symbol": "300760.SZ",  "logic": "医疗器械龙头，医疗基建扩容受益"},
            {"name": "药明康德", "symbol": "603259.SS",  "logic": "CXO全球龙头，创新药研发加速受益（关注地缘风险）"},
            {"name": "爱尔眼科", "symbol": "300015.SZ",  "logic": "消费医疗连锁扩张，人口老龄化需求持续"},
        ],
        "risk": "医保控费持续推进，集采扩围对部分细分领域价格压制",
    },
    {
        "id": "NPC2025_DEFENSE",
        "category": "两会",
        "title": "2025两会：国防军工与科技自立",
        "date": date(2025, 3, 5),
        "summary": (
            "国防预算增长7.2%，延续高增长态势；"
            "强调武器装备现代化、信息化建设；"
            "加速推进航空航天、北斗应用、无人机等自主可控领域。"
        ),
        "direction": "利好",
        "intensity": 5,
        "sectors": ["军工航空", "航天卫星", "无人机", "军用电子"],
        "etf_symbols": ["512660.SS"],
        "stocks": [
            {"name": "中航沈飞", "symbol": "600760.SS",  "logic": "战斗机核心整机制造，国防预算增长直接受益"},
            {"name": "中直股份", "symbol": "600038.SS",  "logic": "直升机龙头，军用需求持续扩大"},
            {"name": "航发动力", "symbol": "600893.SS",  "logic": "航空发动机核心，自主可控最重要环节"},
            {"name": "中兵红箭", "symbol": "000519.SZ",  "logic": "反坦克导弹等精确制导武器，装备升级受益"},
            {"name": "紫光国微", "symbol": "002049.SZ",  "logic": "军用芯片、FPGA自主可控，安全可控核心标的"},
        ],
        "risk": "军工订单节奏与交付进度存在不确定性；估值偏高需注意",
    },
    {
        "id": "IND_SEMICONDUCTOR",
        "category": "产业政策",
        "title": "半导体自主可控：大基金三期持续发力",
        "date": date(2024, 5, 1),
        "summary": (
            "国家集成电路产业投资基金三期注册资本3440亿元，"
            "重点支持芯片设计、先进制程制造、封装测试、设备材料全链条；"
            "配套出台税收优惠和研发补贴政策。"
        ),
        "direction": "利好",
        "intensity": 5,
        "sectors": ["芯片设计", "晶圆制造", "半导体设备", "半导体材料", "封装测试"],
        "etf_symbols": ["512480.SS", "159995.SZ"],
        "stocks": [
            {"name": "中芯国际", "symbol": "688981.SS",  "logic": "国内最先进晶圆制造商，大基金核心持股"},
            {"name": "北方华创", "symbol": "002371.SZ",  "logic": "国产半导体设备龙头，设备国产化率提升受益"},
            {"name": "中微公司", "symbol": "688012.SS",  "logic": "刻蚀设备领军，在先进制程领域突破明显"},
            {"name": "澜起科技", "symbol": "688008.SS",  "logic": "内存接口芯片设计，自主可控受益"},
            {"name": "华润微",   "symbol": "688396.SS",  "logic": "功率半导体制造，新能源+汽车芯片双需求"},
        ],
        "risk": "美国出口管制持续，先进设备进口受限，研发突破周期较长",
    },
    {
        "id": "IND_SOLAR",
        "category": "产业政策",
        "title": "双碳战略：光伏风电装机加速",
        "date": date(2024, 1, 1),
        "summary": (
            "国家能源局要求2025年全国新增光伏装机不低于300GW；"
            "绿证交易市场扩容，促进可再生能源消纳；"
            "支持分布式光伏、海上风电重大项目审批提速。"
        ),
        "direction": "利好",
        "intensity": 4,
        "sectors": ["光伏组件", "光伏逆变器", "风电整机", "储能", "绿电运营"],
        "etf_symbols": ["516160.SS", "159864.SZ"],
        "stocks": [
            {"name": "隆基绿能", "symbol": "601012.SS",  "logic": "全球最大光伏组件企业，装机政策直接受益"},
            {"name": "阳光电源", "symbol": "300274.SZ",  "logic": "光伏逆变器+储能系统双龙头"},
            {"name": "明阳智能", "symbol": "601615.SS",  "logic": "海上风电主机龙头，政策重点支持方向"},
            {"name": "特变电工", "symbol": "600089.SS",  "logic": "特高压输变电+光伏制造，绿电传输受益"},
            {"name": "亿纬锂能", "symbol": "300014.SZ",  "logic": "大储能电池核心供应商，储能赛道放量"},
        ],
        "risk": "组件价格下行压力，产能过剩担忧，出口受贸易摩擦影响",
    },
    {
        "id": "IND_DIGITALGOV",
        "category": "产业政策",
        "title": "数字中国：数字政府与数据要素",
        "date": date(2024, 3, 1),
        "summary": (
            "数字中国建设整体布局规划深化落实；"
            "数据要素市场化配置改革，推进全国数据交易所建设；"
            "政务云、政务AI采购加速，信创国产替代提速。"
        ),
        "direction": "利好",
        "intensity": 4,
        "sectors": ["信创/国产软件", "政务云", "数据安全", "电子政务", "网络安全"],
        "etf_symbols": ["515010.SS", "159813.SZ"],
        "stocks": [
            {"name": "用友网络", "symbol": "600588.SS",  "logic": "国产企业管理软件龙头，信创替代核心受益"},
            {"name": "深信服",   "symbol": "300454.SZ",  "logic": "网络安全+云计算，数字政府安全可控受益"},
            {"name": "奇安信",   "symbol": "688561.SS",  "logic": "政务网络安全核心供应商，数据安全受益"},
            {"name": "中国软件", "symbol": "600536.SS",  "logic": "央企信创软件旗舰，政府采购直接受益"},
        ],
        "risk": "信创政策推进节奏低于预期；商业化落地及盈利兑现周期较长",
    },
    {
        "id": "MACRO_EASING",
        "category": "货币财政",
        "title": "适度宽松货币政策：降准降息周期开启",
        "date": date(2025, 1, 1),
        "summary": (
            "央行明确2025年货币政策基调由稳健转为适度宽松；"
            "全年降准0.5至1个百分点，降息10至20bp；"
            "支持实体经济融资成本下降，提振资产价格。"
        ),
        "direction": "利好",
        "intensity": 5,
        "sectors": ["大金融（银行/券商/保险）", "房地产", "消费", "成长股"],
        "etf_symbols": ["512800.SS", "159915.SZ", "512880.SS"],
        "stocks": [
            {"name": "招商银行", "symbol": "600036.SS",  "logic": "零售银行龙头，宽松环境贷款需求回暖受益"},
            {"name": "中信证券", "symbol": "600030.SS",  "logic": "降息利好股市活跃度，券商业绩弹性最大"},
            {"name": "中国平安", "symbol": "601318.SS",  "logic": "保险+银行综合金融，低利率环境长期配置价值"},
            {"name": "万科A",   "symbol": "000002.SZ",  "logic": "地产龙头，降息降低房贷成本，销售端有望回暖"},
            {"name": "东方证券", "symbol": "600958.SS",  "logic": "宽松环境资本市场活跃，财富管理弹性较大"},
        ],
        "risk": "降息幅度低于预期；房地产需求复苏慢；银行息差收窄压力",
    },
    {
        "id": "INTL_TARIFF",
        "category": "国际形势",
        "title": "中美贸易摩擦：关税升级与出口压力",
        "date": date(2025, 4, 1),
        "summary": (
            "美国宣布对中国商品加征145%关税，中方反制84%；"
            "涉及电子、机械、纺织、化工等多个领域；"
            "出口依赖型企业面临较大不确定性，内需替代逻辑增强。"
        ),
        "direction": "利空",
        "intensity": 5,
        "sectors": ["出口电子", "纺织服装", "家具", "太阳能出口"],
        "etf_symbols": [],
        "stocks": [
            {"name": "立讯精密", "symbol": "002475.SZ",  "logic": "苹果供应链，对美出口依赖大，关税风险高"},
            {"name": "海康威视", "symbol": "002415.SZ",  "logic": "已在美制裁名单，贸易摩擦加剧对海外业务压制"},
            {"name": "安克创新", "symbol": "300866.SZ",  "logic": "消费电子跨境出口企业，关税直接压制利润"},
        ],
        "risk": "关税谈判若达成协议，相关股票存在较大修复弹性",
    },
    {
        "id": "INTL_BELTROAD",
        "category": "国际形势",
        "title": "一带一路：基建出海与产能合作",
        "date": date(2024, 1, 1),
        "summary": (
            "持续深化共建一带一路，推动基础设施、工业园区、能源合作；"
            "支持中国企业走出去，在东南亚、中亚、非洲建立制造基地；"
            "海外业务能有效规避贸易壁垒，出海逻辑长期成立。"
        ),
        "direction": "利好",
        "intensity": 3,
        "sectors": ["建筑工程出海", "电力设备出海", "工程机械出海", "轨道交通出海"],
        "etf_symbols": [],
        "stocks": [
            {"name": "中国交建", "symbol": "601800.SS",  "logic": "海外基建订单持续增长，一带一路核心受益"},
            {"name": "中国电建", "symbol": "601669.SS",  "logic": "海外水电、能源项目，承接一带一路电力建设"},
            {"name": "中联重科", "symbol": "000157.SZ",  "logic": "工程机械出海竞争力强，东南亚市场扩张加速"},
            {"name": "中国中车", "symbol": "601766.SS",  "logic": "高铁动车出口、城轨项目，一带一路轨交核心"},
        ],
        "risk": "海外政治风险、汇率风险、项目回款周期长",
    },
]


def get_all_policies() -> list:
    return POLICY_DB


def get_policies_by_category(category: str) -> list:
    if category == "全部":
        return POLICY_DB
    return [p for p in POLICY_DB if p["category"] == category]


def get_policy_categories() -> list:
    cats = []
    for p in POLICY_DB:
        if p["category"] not in cats:
            cats.append(p["category"])
    return ["全部"] + cats


def get_all_policy_stocks() -> list:
    seen, result = set(), []
    for policy in POLICY_DB:
        for s in policy.get("stocks", []):
            sym = s.get("symbol", "")
            if not sym or ".HK" in sym or sym in ("无A股", ""):
                continue
            if sym not in seen:
                seen.add(sym)
                result.append({
                    "name":         s["name"],
                    "symbol":       sym,
                    "logic":        s["logic"],
                    "policy_title": policy["title"],
                    "policy_id":    policy["id"],
                    "category":     policy["category"],
                    "direction":    policy["direction"],
                    "intensity":    policy["intensity"],
                })
    return result


def get_key_research_symbols() -> list:
    return list({s["symbol"] for s in get_all_policy_stocks() if s["direction"] == "利好"})


def get_risk_symbols() -> list:
    return list({s["symbol"] for s in get_all_policy_stocks() if s["direction"] == "利空"})


def get_policy_for_stock(symbol: str) -> list:
    result = []
    for policy in POLICY_DB:
        for s in policy.get("stocks", []):
            if s.get("symbol") == symbol:
                result.append({"policy": policy, "stock_logic": s["logic"]})
    return result


def score_policy_impact(symbol: str) -> dict:
    related = get_policy_for_stock(symbol)
    bull = sum(i["policy"]["intensity"] for i in related if i["policy"]["direction"] == "利好")
    bear = sum(i["policy"]["intensity"] for i in related if i["policy"]["direction"] == "利空")
    net  = bull - bear

    if   net >= 8: conclusion = "政策强力支持，多重利好叠加，建议重点关注"
    elif net >= 4: conclusion = "政策明确利好，建议纳入重点研究池"
    elif net >= 1: conclusion = "有一定政策支持，结合技术面综合判断"
    elif net == 0: conclusion = "政策影响中性，以基本面和技术面为主"
    elif net >= -3: conclusion = "存在政策压制风险，需谨慎观察"
    else:           conclusion = "政策明显利空，建议回避或做好风险对冲"

    return {"net_score": net, "bull_score": bull, "bear_score": bear,
            "policies": related, "conclusion": conclusion}


def get_intensity_stars(n: int) -> str:
    return "★" * n + "☆" * (5 - n)


DIRECTION_COLOR = {"利好": "#00C851", "利空": "#FF4444", "中性": "#FFBB33"}
CATEGORY_ICON   = {"两会": "🏛️", "产业政策": "🏭", "货币财政": "💰", "国际形势": "🌐"}
