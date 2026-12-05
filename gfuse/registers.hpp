#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <variant>

namespace gfuse::amd {

class VReg {
 public:
  explicit constexpr VReg(std::size_t index) : index_(index) {
    if (index > 255) {
      throw std::out_of_range("VGPR index must be in 0..255");
    }
  }
  constexpr unsigned index() const { return index_; }
  bool operator==(const VReg&) const = default;

 private:
  unsigned index_;
};

class SReg {
 public:
  explicit constexpr SReg(std::size_t index) : index_(index) {
    if (index > 105 && index != 106 && index != 107 && index != 117 && index != 124 &&
        index != 126 && index != 127) {
      throw std::out_of_range("invalid SGPR or special register index");
    }
  }
  constexpr unsigned index() const { return index_; }
  bool operator==(const SReg&) const = default;

 private:
  unsigned index_;
};

struct Negated {
  std::variant<VReg, SReg> reg;
};

inline Negated operator-(VReg reg) {
  return {reg};
}
inline Negated operator-(SReg reg) {
  return {reg};
}

using Source = std::variant<VReg, SReg, std::int64_t, double>;
using FloatSource = std::variant<VReg, SReg, std::int64_t, double, Negated>;
using ScalarSource = std::variant<SReg, std::int64_t>;

inline constexpr SReg vcc_lo{106}, vcc_hi{107}, ttmp9{117}, null{124}, exec_lo{126}, exec_hi{127};

inline constexpr VReg v0{0}, v1{1}, v2{2}, v3{3}, v4{4}, v5{5}, v6{6}, v7{7};
inline constexpr VReg v8{8}, v9{9}, v10{10}, v11{11}, v12{12}, v13{13}, v14{14}, v15{15};
inline constexpr VReg v16{16}, v17{17}, v18{18}, v19{19}, v20{20}, v21{21}, v22{22}, v23{23};
inline constexpr VReg v24{24}, v25{25}, v26{26}, v27{27}, v28{28}, v29{29}, v30{30}, v31{31};
inline constexpr VReg v32{32}, v33{33}, v34{34}, v35{35}, v36{36}, v37{37}, v38{38}, v39{39};
inline constexpr VReg v40{40}, v41{41}, v42{42}, v43{43}, v44{44}, v45{45}, v46{46}, v47{47};
inline constexpr VReg v48{48}, v49{49}, v50{50}, v51{51}, v52{52}, v53{53}, v54{54}, v55{55};
inline constexpr VReg v56{56}, v57{57}, v58{58}, v59{59}, v60{60}, v61{61}, v62{62}, v63{63};
inline constexpr VReg v64{64}, v65{65}, v66{66}, v67{67}, v68{68}, v69{69}, v70{70}, v71{71};
inline constexpr VReg v72{72}, v73{73}, v74{74}, v75{75}, v76{76}, v77{77}, v78{78}, v79{79};
inline constexpr VReg v80{80}, v81{81}, v82{82}, v83{83}, v84{84}, v85{85}, v86{86}, v87{87};
inline constexpr VReg v88{88}, v89{89}, v90{90}, v91{91}, v92{92}, v93{93}, v94{94}, v95{95};
inline constexpr VReg v96{96}, v97{97}, v98{98}, v99{99}, v100{100}, v101{101}, v102{102},
    v103{103};
inline constexpr VReg v104{104}, v105{105}, v106{106}, v107{107}, v108{108}, v109{109}, v110{110},
    v111{111};
inline constexpr VReg v112{112}, v113{113}, v114{114}, v115{115}, v116{116}, v117{117}, v118{118},
    v119{119};
inline constexpr VReg v120{120}, v121{121}, v122{122}, v123{123}, v124{124}, v125{125}, v126{126},
    v127{127};
inline constexpr VReg v128{128}, v129{129}, v130{130}, v131{131}, v132{132}, v133{133}, v134{134},
    v135{135};
inline constexpr VReg v136{136}, v137{137}, v138{138}, v139{139}, v140{140}, v141{141}, v142{142},
    v143{143};
inline constexpr VReg v144{144}, v145{145}, v146{146}, v147{147}, v148{148}, v149{149}, v150{150},
    v151{151};
inline constexpr VReg v152{152}, v153{153}, v154{154}, v155{155}, v156{156}, v157{157}, v158{158},
    v159{159};
inline constexpr VReg v160{160}, v161{161}, v162{162}, v163{163}, v164{164}, v165{165}, v166{166},
    v167{167};
inline constexpr VReg v168{168}, v169{169}, v170{170}, v171{171}, v172{172}, v173{173}, v174{174},
    v175{175};
inline constexpr VReg v176{176}, v177{177}, v178{178}, v179{179}, v180{180}, v181{181}, v182{182},
    v183{183};
inline constexpr VReg v184{184}, v185{185}, v186{186}, v187{187}, v188{188}, v189{189}, v190{190},
    v191{191};
inline constexpr VReg v192{192}, v193{193}, v194{194}, v195{195}, v196{196}, v197{197}, v198{198},
    v199{199};
inline constexpr VReg v200{200}, v201{201}, v202{202}, v203{203}, v204{204}, v205{205}, v206{206},
    v207{207};
inline constexpr VReg v208{208}, v209{209}, v210{210}, v211{211}, v212{212}, v213{213}, v214{214},
    v215{215};
inline constexpr VReg v216{216}, v217{217}, v218{218}, v219{219}, v220{220}, v221{221}, v222{222},
    v223{223};
inline constexpr VReg v224{224}, v225{225}, v226{226}, v227{227}, v228{228}, v229{229}, v230{230},
    v231{231};
inline constexpr VReg v232{232}, v233{233}, v234{234}, v235{235}, v236{236}, v237{237}, v238{238},
    v239{239};
inline constexpr VReg v240{240}, v241{241}, v242{242}, v243{243}, v244{244}, v245{245}, v246{246},
    v247{247};
inline constexpr VReg v248{248}, v249{249}, v250{250}, v251{251}, v252{252}, v253{253}, v254{254},
    v255{255};

inline constexpr SReg s0{0}, s1{1}, s2{2}, s3{3}, s4{4}, s5{5}, s6{6}, s7{7};
inline constexpr SReg s8{8}, s9{9}, s10{10}, s11{11}, s12{12}, s13{13}, s14{14}, s15{15};
inline constexpr SReg s16{16}, s17{17}, s18{18}, s19{19}, s20{20}, s21{21}, s22{22}, s23{23};
inline constexpr SReg s24{24}, s25{25}, s26{26}, s27{27}, s28{28}, s29{29}, s30{30}, s31{31};
inline constexpr SReg s32{32}, s33{33}, s34{34}, s35{35}, s36{36}, s37{37}, s38{38}, s39{39};
inline constexpr SReg s40{40}, s41{41}, s42{42}, s43{43}, s44{44}, s45{45}, s46{46}, s47{47};
inline constexpr SReg s48{48}, s49{49}, s50{50}, s51{51}, s52{52}, s53{53}, s54{54}, s55{55};
inline constexpr SReg s56{56}, s57{57}, s58{58}, s59{59}, s60{60}, s61{61}, s62{62}, s63{63};
inline constexpr SReg s64{64}, s65{65}, s66{66}, s67{67}, s68{68}, s69{69}, s70{70}, s71{71};
inline constexpr SReg s72{72}, s73{73}, s74{74}, s75{75}, s76{76}, s77{77}, s78{78}, s79{79};
inline constexpr SReg s80{80}, s81{81}, s82{82}, s83{83}, s84{84}, s85{85}, s86{86}, s87{87};
inline constexpr SReg s88{88}, s89{89}, s90{90}, s91{91}, s92{92}, s93{93}, s94{94}, s95{95};
inline constexpr SReg s96{96}, s97{97}, s98{98}, s99{99}, s100{100}, s101{101}, s102{102},
    s103{103};
inline constexpr SReg s104{104}, s105{105};
}  // namespace gfuse::amd
