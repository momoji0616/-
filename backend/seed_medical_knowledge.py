"""
Seed medical knowledge base with lung nodule information
"""
import pymysql
from datetime import datetime, timezone

MYSQL_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': '123456',
    'database': 'lung_nodule_system',
    'charset': 'utf8mb4'
}

def utc_now():
    return datetime.now(timezone.utc).isoformat()

KNOWLEDGE_DATA = [
    # 结节分类
    {
        "category": "结节分类",
        "keyword": "肺结节,结节大小,结节分类",
        "content": "肺结节按大小分为：微小结节（<5mm）、小结节（5-10mm）、结节（>10mm）。按密度分为：实性结节、部分实性结节（混合磨玻璃结节）、纯磨玻璃结节（GGO）。实性结节恶性概率相对较低，磨玻璃结节需要密切随访。",
        "reference": "Fleischner Society 2017指南"
    },
    {
        "category": "结节分类",
        "keyword": "磨玻璃结节,GGO,毛玻璃结节",
        "content": "磨玻璃结节（GGO）是指CT上呈现云雾状、密度略高于周围肺组织但不掩盖血管纹理的结节。纯GGO恶性概率约18-63%，混合GGO恶性概率更高。GGO生长缓慢，需要长期随访。",
        "reference": "中华医学会呼吸病学分会肺癌学组"
    },

    # 随访建议
    {
        "category": "随访建议",
        "keyword": "复查时间,随访,CT复查",
        "content": "肺结节随访时间建议：<6mm的实性结节，低危患者无需随访；6-8mm实性结节，6-12个月复查；>8mm实性结节，3个月复查。纯GGO <6mm可年度随访，≥6mm建议6-12个月复查。部分实性结节需要3-6个月复查。",
        "reference": "Fleischner Society 2017指南"
    },
    {
        "category": "随访建议",
        "keyword": "结节增大,结节变化,倍增时间",
        "content": "结节倍增时间（VDT）是评估结节性质的重要指标。VDT<400天提示恶性可能，VDT>600天提示良性可能。结节直径增加2mm或体积增加25%视为有意义的增长，需要进一步评估。",
        "reference": "NCCN肺癌筛查指南"
    },

    # 危险因素
    {
        "category": "危险因素",
        "keyword": "肺癌风险,高危因素,吸烟",
        "content": "肺癌高危因素包括：年龄≥50岁、吸烟史≥20包年、有肺癌家族史、既往肺部疾病史（COPD、肺纤维化）、职业暴露（石棉、氡）。高危人群建议每年进行低剂量CT筛查。",
        "reference": "中国肺癌低剂量CT筛查指南"
    },

    # 诊断方法
    {
        "category": "诊断方法",
        "keyword": "活检,穿刺,支气管镜,PET-CT",
        "content": "肺结节诊断方法包括：影像学随访、PET-CT检查、经皮肺穿刺活检、支气管镜检查、手术切除活检。选择哪种方法取决于结节大小、位置、患者状况和恶性风险评估。",
        "reference": "肺结节诊治中国专家共识"
    },
    {
        "category": "诊断方法",
        "keyword": "低剂量CT,LDCT,CT检查",
        "content": "低剂量CT（LDCT）是肺癌筛查的金标准，辐射剂量仅为常规CT的1/5-1/10。推荐高危人群每年进行LDCT筛查。LDCT可以发现早期肺癌，显著降低肺癌死亡率。",
        "reference": "NELSON研究、NLST研究"
    },

    # 治疗方案
    {
        "category": "治疗方案",
        "keyword": "手术,微创手术,胸腔镜",
        "content": "早期肺癌首选手术治疗。手术方式包括：肺叶切除、肺段切除、楔形切除。微创胸腔镜手术（VATS）创伤小、恢复快，是目前主流术式。对于<2cm的周围型肺癌，肺段切除与肺叶切除疗效相当。",
        "reference": "NCCN非小细胞肺癌临床实践指南"
    },
    {
        "category": "治疗方案",
        "keyword": "消融,射频消融,冷冻消融",
        "content": "对于不能耐受手术的早期肺癌患者，可以考虑消融治疗，包括射频消融（RFA）、微波消融（MWA）、冷冻消融。消融治疗创伤小，但局部复发率高于手术。",
        "reference": "中国肺癌消融治疗专家共识"
    },

    # 良性结节
    {
        "category": "良性结节",
        "keyword": "良性结节,钙化,炎症",
        "content": "良性肺结节常见原因：陈旧性肉芽肿、炎症、错构瘤、淋巴结。良性特征包括：完全钙化、脂肪密度、2年以上无变化。但即使有良性特征，仍需根据临床情况决定是否随访。",
        "reference": "肺结节诊治中国专家共识"
    },

    # 症状相关
    {
        "category": "症状",
        "keyword": "咳嗽,咳血,胸痛,气促",
        "content": "早期肺癌通常无症状，多为体检发现。出现症状时可能已是中晚期。常见症状包括：持续咳嗽、痰中带血、胸痛、气促、声音嘶哑、体重下降。出现这些症状应及时就医。",
        "reference": "肺癌诊疗规范"
    },

    # 预防
    {
        "category": "预防",
        "keyword": "戒烟,预防,生活方式",
        "content": "肺癌预防措施：戒烟是最重要的预防措施；避免二手烟；减少职业暴露；保持健康生活方式；高危人群定期筛查；室内通风；减少厨房油烟。戒烟10年后肺癌风险可降低50%。",
        "reference": "WHO肺癌预防指南"
    }
]

def seed_knowledge():
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()

    # 清空现有数据
    cursor.execute("DELETE FROM medical_knowledge")

    # 插入知识库数据
    for item in KNOWLEDGE_DATA:
        cursor.execute(
            """
            INSERT INTO medical_knowledge (category, keyword, content, reference, created_at)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (item["category"], item["keyword"], item["content"], item["reference"], utc_now())
        )

    conn.commit()
    cursor.close()
    conn.close()
    print(f"成功导入 {len(KNOWLEDGE_DATA)} 条医学知识！")

if __name__ == '__main__':
    seed_knowledge()
