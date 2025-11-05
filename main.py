# 忽略jieba的pkg_resources废弃警告（避免干扰）
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='jieba')

# 导入所需库
from docx import Document
import re
import jieba
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------- 1. 读取并清理歌词 ----------------------
def read_clean_lyrics(docx_path):
    """读取docx歌词文件，清理格式并提取纯歌词（过滤非歌词行、时间戳）"""
    doc = Document(docx_path)
    all_songs_lyrics = []  # 存储每首歌的纯歌词
    current_song = []     # 临时存储当前歌曲歌词
    
    # 过滤非歌词行的关键词（可根据实际歌词格式补充）
    filter_keywords = ["作词", "作曲", "编曲", "制作人", "监制", "发行公司", "专辑", "演唱", "混音", "录音"]
    
    for para in doc.paragraphs:
        para_text = para.text.strip()
        if not para_text:  # 跳过空行
            continue
        
        # 过滤非歌词行（含作词/作曲等关键词的行）
        if any(keyword in para_text for keyword in filter_keywords):
            continue
        
        # 去除时间戳（如[00:01.050]、[03:45]等格式）
        clean_text = re.sub(r"\[\d{2}:\d{2}(?:\.\d{3})?\]", "", para_text)
        
        # 处理歌曲分隔符（如---、===等），分割不同歌曲
        if clean_text.startswith(("---", "===", "###")):
            if current_song:  # 保存上一首歌（避免空列表）
                all_songs_lyrics.append("\n".join(current_song))
                current_song = []
            continue
        
        # 保存当前歌词行（确保清理后非空）
        if clean_text:
            current_song.append(clean_text)
    
    # 保存最后一首歌（循环结束后可能残留）
    if current_song:
        all_songs_lyrics.append("\n".join(current_song))
    
    return all_songs_lyrics

# ---------------------- 2. 加载地名数据库（支持exclude过滤） ----------------------
def load_place_database(csv_path):
    """加载地名数据库，过滤exclude=1的条目，返回地名集合和类型映射"""
    place_df = pd.read_csv(csv_path, encoding="utf-8-sig")
    
    # 过滤需要排除的地名（exclude=1）
    place_df = place_df[place_df["exclude"] != 1].reset_index(drop=True)
    
    # 生成快速匹配用的地名集合
    place_set = set(place_df["place_name"].tolist())
    # 生成地名→类型的映射（用于统计结果补充）
    place_type_map = dict(zip(place_df["place_name"], place_df["place_type"]))
    # 生成地名→区域的映射（可选，用于后续地域分析）
    place_region_map = dict(zip(place_df["place_name"], place_df["region"]))
    
    print(f"成功加载地名数据库：共 {len(place_set)} 个有效地名")
    return place_set, place_type_map, place_region_map

# ---------------------- 3. 优化版地名提取（双维度统计） ----------------------
def extract_places_basic(lyrics_list, place_set, place_type_map, place_region_map):
    """
    提取歌词中的地名，同时统计两个维度：
    1. 总出现次数：同一首歌中重复出现的地名累计计数
    2. 出现歌曲数：同一首歌中同一地名只算1次（按歌曲去重）
    返回：详细记录、按歌曲数统计、按总次数统计
    """
    place_stats = []  # 存储每一次地名出现的详细记录（含歌曲序号、地名、类型、区域）
    song_place_set = set()  # 存储（歌曲序号+地名）组合，用于按歌曲去重统计
    
    # 地名同义词映射（解决歌词中变体表述，如"英伦"→"英国"）
    synonym_map = {
        "英伦": "英国",
        "美利坚": "美国",
        "米国": "美国",
        "东瀛": "日本",
        "扶桑": "日本",
        "港岛": "中国香港",
        "北平": "北京",
        "金陵": "南京",
        "姑苏": "苏州",
        "羊城": "广州",
        "蓉城": "成都",
        "山城": "重庆",
        "冰城": "哈尔滨"
    }
    
    for song_idx, lyrics in enumerate(lyrics_list):
        # 结巴分词（精确模式，提高地名匹配准确率）
        words = jieba.lcut(lyrics, cut_all=False)
        
        # 遍历分词，匹配地名（支持同义词替换）
        for word in words:
            # 同义词替换（将歌词中的变体转为标准地名）
            standard_word = synonym_map.get(word, word)
            
            # 匹配地名库
            if standard_word in place_set:
                # 记录每一次出现（用于总次数统计）
                place_stats.append({
                    "song_index": song_idx + 1,  # 歌曲序号（从1开始，便于对应歌曲）
                    "place_name": standard_word,  # 统一为标准地名
                    "place_type": place_type_map[standard_word],
                    "region": place_region_map[standard_word],
                    "original_word": word  # 保留歌词中原始表述（便于核查）
                })
                # 记录（歌曲+标准地名）组合（用于按歌曲去重）
                song_place_set.add((song_idx + 1, standard_word))
    
    # 1. 详细记录DataFrame（含每一次出现的完整信息）
    detail_df = pd.DataFrame(place_stats)
    
    # 2. 按出现歌曲数统计（去重）
    song_count_list = [{"place_name": sp[1]} for sp in song_place_set]
    song_count_df = pd.DataFrame(song_count_list)["place_name"].value_counts().reset_index()
    song_count_df.columns = ["place_name", "appear_song_count"]
    # 补充类型和区域信息
    song_count_df["place_type"] = song_count_df["place_name"].map(place_type_map)
    song_count_df["region"] = song_count_df["place_name"].map(place_region_map)
    
    # 3. 按总出现次数统计（不去重）
    total_count_df = detail_df["place_name"].value_counts().reset_index()
    total_count_df.columns = ["place_name", "total_appear_count"]
    # 补充类型和区域信息
    total_count_df["place_type"] = total_count_df["place_name"].map(place_type_map)
    total_count_df["region"] = total_count_df["place_name"].map(place_region_map)
    
    return detail_df, song_count_df, total_count_df

# ---------------------- 4. 优化版可视化（双维度图表） ----------------------
def plot_place_distribution(stat_df, stat_type="song", top_n=10):
    """
    生成高频地名分布柱状图，支持两种统计维度：
    - stat_type="song"：按出现歌曲数排序（默认）
    - stat_type="total"：按总出现次数排序
    """
    # 设置中文字体（兼容Windows/Mac/Linux，避免乱码）
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",  # Windows
        "Heiti TC",         # Mac
        "WenQuanYi Zen Hei",# Linux
        "SimSun"            #  fallback
    ]
    plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题
    
    # 选择统计字段和图表标题
    if stat_type == "song":
        y_col = "appear_song_count"
        title = f"林夕歌词高频地名分布（按出现歌曲数，前{top_n}名）"
        y_label = "出现歌曲数"
    elif stat_type == "total":
        y_col = "total_appear_count"
        title = f"林夕歌词高频地名分布（按总出现次数，前{top_n}名）"
        y_label = "总出现次数"
    else:
        raise ValueError("stat_type只能是 'song' 或 'total'")
    
    # 取前N个高频地名（按统计字段降序）
    top_places = stat_df.head(top_n).sort_values(by=y_col, ascending=True)  # 横向柱状图更易读
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        y=top_places["place_name"],
        width=top_places[y_col],
        color="#2E86AB",  # 蓝色系，美观且专业
        alpha=0.8
    )
    
    # 在柱状图上添加数值标签
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.1,  # 数值在柱子右侧
            bar.get_y() + bar.get_height()/2,
            f"{int(width)}",
            ha="left", va="center", fontsize=10, fontweight="bold"
        )
    
    # 设置图表样式
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.set_xlabel(y_label, fontsize=12)
    ax.set_ylabel("地名", fontsize=12)
    ax.grid(axis="x", alpha=0.3, linestyle="--")  # 横向网格线，便于读数
    ax.set_axisbelow(True)  # 网格线在柱子下方
    
    # 调整布局，避免标签截断
    plt.tight_layout()
    
    # 保存图表（高清，支持缩放）
    plt.savefig(
        f"place_distribution_{stat_type}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"  # 背景白色，避免透明背景在某些软件中显示异常
    )
    plt.close()
    print(f"✅ 图表已保存：place_distribution_{stat_type}.png")

# ---------------------- 主函数（整合所有流程） ----------------------
def main():
    # 配置文件路径（请确保这3个文件在同一文件夹下）
    docx_path = "sing collection.docx"  # 你的歌词文件
    place_csv_path = "place_names.csv"  # 优化后的地名数据库
    
    print("="*50)
    print("          林夕歌词地名分布分析工具（优化完整版）")
    print("="*50)
    
    # 步骤1：读取并清理歌词
    print("\n1. 正在读取并清理歌词...")
    lyrics_list = read_clean_lyrics(docx_path)
    print(f"   ✅ 成功提取 {len(lyrics_list)} 首歌曲的纯歌词")
    
    # 步骤2：加载地名数据库
    print("\n2. 正在加载地名数据库...")
    place_set, place_type_map, place_region_map = load_place_database(place_csv_path)
    
    # 步骤3：提取地名并双维度统计
    print("\n3. 正在提取地名并统计...")
    detail_df, song_count_df, total_count_df = extract_places_basic(
        lyrics_list, place_set, place_type_map, place_region_map
    )
    
    # 保存统计结果（CSV文件，便于后续分析）
    detail_df.to_csv("place_detail_full.csv", index=False, encoding="utf-8-sig")  # 每一次出现的详细记录
    song_count_df.to_csv("place_count_by_song.csv", index=False, encoding="utf-8-sig")  # 按歌曲数统计
    total_count_df.to_csv("place_count_by_total.csv", index=False, encoding="utf-8-sig")  # 按总次数统计
    print("   ✅ 统计结果已保存：")
    print("      - place_detail_full.csv：地名出现详细记录（含歌曲序号、原始表述）")
    print("      - place_count_by_song.csv：地名出现歌曲数统计（去重）")
    print("      - place_count_by_total.csv：地名总出现次数统计（不去重）")
    
    # 步骤4：生成双维度可视化图表
    print("\n4. 正在生成可视化图表...")
    plot_place_distribution(song_count_df, stat_type="song", top_n=10)  # 按歌曲数
    plot_place_distribution(total_count_df, stat_type="total", top_n=10)  # 按总次数
    
    # 步骤5：输出核心结果摘要
    print("\n" + "="*50)
    print("                      核心结果摘要")
    print("="*50)
    print(f"📊 共识别出 {len(song_count_df)} 个不同地名")
    print(f"🏆 出现歌曲数Top5：")
    for idx, row in song_count_df.head(5).iterrows():
        print(f"   {idx+1}. {row['place_name']} - {row['appear_song_count']} 首歌")
    print(f"\n🔥 总出现次数Top5：")
    for idx, row in total_count_df.head(5).iterrows():
        print(f"   {idx+1}. {row['place_name']} - {row['total_appear_count']} 次")
    print("\n✅ 分析完成！所有结果文件已保存到当前文件夹～")

# ---------------------- 运行入口 ----------------------
if __name__ == "__main__":
    main()
